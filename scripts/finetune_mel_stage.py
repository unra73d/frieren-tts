"""Continue the training of the mel stage of a finished model on new data, for example in a new language.

The regular trainer changes only the acoustic part (text to acoustic states). The mel stage, which turns these states into
a spectrogram, stays as it was: it has never met sounds that its first data lacks. This script freezes the acoustic part
and the vocoder and goes on with both halves of the mel stage from where they are.

    python scripts/finetune_mel_stage.py MODEL.pt DATA OUTPUT.pt --check          # only the errors, by language
    python scripts/finetune_mel_stage.py MODEL.pt DATA OUTPUT.pt --steps 5000

MODEL is a whole model (attach_generator.py). The language is the part of a row's id before "-" (cs, csr, en), else uk.
OUTPUT is written at every --save-every steps, with the averaged weights. A file named STOP next to it ends the training.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from vocos.feature_extractors import MelSpectrogramFeatures

from liltts.batching import LengthGroupedSampler, assemble
from liltts.checkpoint import load_checkpoint, read_container, write_container
from liltts.dataset import SpeechDataset


def language(key):
    return next((name for name in ("cs", "en") if key.startswith(name) and "-" in key), "uk")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-frames", type=int, default=6000)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--eval-limit", type=int, default=16, help="held-out rows of every language")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = args.device

    model = load_checkpoint(args.model, device).eval()
    c = model.config
    if not c.flow_head:
        raise SystemExit("the model has no flow mel stage")
    for p in model.parameters():
        p.requires_grad_(False)
    stage = model.mel_stage                         # its mean and std stay: the weights are used to them
    feature = MelSpectrogramFeatures(sample_rate=c.sampling_rate_hz, n_fft=1024, hop_length=c.frame_shift_samples,
                                     n_mels=c.mel_band_count, padding="center").to(device)
    there = lambda name: args.data / name if (args.data / name).exists() else None
    options = dict(force_vowel_voicing=True, style_file=there("styles.json"), focus_file=there("focus.json"))
    held = SpeechDataset(args.data / "annotations" / "validation.jsonl", c, keep_in_memory=False, **options)

    def example(batch):
        """What the acoustic part gives for a recording, and the spectrogram of the recording."""
        with torch.no_grad():
            own = torch.zeros(batch["symbol_ids"].shape[0], dtype=torch.bool, device=device)
            passed = model.recorded_pass(batch, 0.0, recorded=own, tests=False)
            target = feature(batch["waveform"].float())[..., :passed.frame_mask.shape[1]].transpose(1, 2)
        return passed.acoustic_states, passed.condition, passed.frame_mask, target

    def coarse(which, acoustic, prosody, mask, target):
        m = mask.to(target.dtype).unsqueeze(-1)
        return ((which.mu_stage(acoustic, prosody, mask) - target).abs() * m).sum() / (m.sum() * c.mel_band_count)

    def evaluate(which):
        """Held-out errors by language: the coarse spectrogram (absolute, log-mel) and the flow loss."""
        sums, generator = {}, torch.Generator().manual_seed(0)
        with torch.no_grad():
            for index, row in enumerate(held.rows):
                total = sums.setdefault(language(row["id"]), [0, 0.0, 0.0])
                if total[0] >= args.eval_limit:
                    continue
                parts = example(assemble([held[index]], device))
                total[0] += 1
                total[1] += float(coarse(which, *parts))
                total[2] += float(which.loss(*parts, generator=generator))
        return {name: {"rows": n, "coarse": round(a / n, 4), "flow": round(b / n, 4)} for name, (n, a, b) in sorted(sums.items())}

    print(json.dumps({"step": 0, "held_out": evaluate(stage)}), flush=True)
    if args.check:
        return

    data = SpeechDataset(args.data / "annotations" / "train.jsonl", c, **options)
    data.warm_up(range(len(data)), threads=args.workers)
    average = copy.deepcopy(stage).eval()
    trainable = list(stage.parameters())
    for p in trainable:
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(trainable, args.lr, betas=(0.8, 0.99), weight_decay=0.01)
    sampler = LengthGroupedSampler(data.frames, args.batch_frames, args.max_batch, args.seed)
    stop = args.output.parent / "STOP"

    def save(step):
        container = read_container(args.model)
        whole = dict(container["model"])
        whole.update({f"mel_stage.{name}": value.detach().cpu() for name, value in average.state_dict().items()})
        torch.save({**container, "model": whole}, args.output)
        print(json.dumps({"step": step, "held_out": evaluate(average), "saved": str(args.output)}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started, running = time.time(), None
    for step in range(1, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, step / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        parts = example(assemble([data[i] for i in next(sampler)], device))
        first, second = coarse(stage, *parts), stage.loss(*parts)
        loss = first + second                       # the flow half does not send its error into the coarse one
        if not torch.isfinite(loss):
            raise SystemExit(f"the loss is not finite at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        with torch.no_grad():
            decay = min(args.ema_decay, (1 + step) / (10 + step))
            for kept, new in zip(average.parameters(), stage.parameters()):
                kept.lerp_(new, 1 - decay)
        now = (first.item(), second.item())
        running = now if running is None else tuple(0.98 * a + 0.02 * b for a, b in zip(running, now))
        if step % 100 == 0:
            print(json.dumps({"step": step, "coarse": round(running[0], 4), "flow": round(running[1], 4),
                              "steps_per_second": round(step / (time.time() - started), 2)}), flush=True)
        last = step == args.steps or stop.exists()
        if last or step % args.save_every == 0:
            save(step)
        if last:
            break


if __name__ == "__main__":
    main()
