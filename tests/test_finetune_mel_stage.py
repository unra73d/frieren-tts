"""scripts/finetune_mel_stage.py on small synthetic material."""

import torch

import json

from test_generator_scripts import run_script
from trainkit import ON_RECORDINGS
from liltts.checkpoint import load_checkpoint, read_container, write_container
from liltts.config import Config
from liltts.network import Network


def test_only_the_mel_stage_learns(corpus, annotations, tmp_path):
    config = Config(**{**corpus.config.to_dict(), **ON_RECORDINGS, "waveform_method": "neural", "mel_stage_width": 12,
                       "mel_stage_blocks": 2, "mel_band_count": 100, "wave_fft_size": 1024, "wave_stage_width": 16,
                       "wave_stage_blocks": 1, "flow_head": True, "flow_small": True, "has_focus_word": False})
    model = tmp_path / "model.pt"
    torch.manual_seed(5)
    write_container(model, Network(config), step=7, annotation="synthetic")
    flags = ("--device", "cpu", "--batch-frames", 600, "--max-batch", 2, "--workers", 1)

    lines, status = run_script("finetune_mel_stage.py", model, annotations.parent, tmp_path / "no.pt", "--check", *flags)
    assert status == 0 and len(lines) == 1 and not (tmp_path / "no.pt").exists()
    before = json.loads(lines[0])["held_out"]["uk"]
    assert before["rows"] > 0

    out = tmp_path / "run" / "model.pt"
    lines, status = run_script("finetune_mel_stage.py", model, annotations.parent, out, "--steps", 30, "--lr", 3e-3,
                               "--save-every", 20, "--ema-decay", 0.8, *flags)
    assert status == 0
    after = json.loads(lines[-1])
    assert after["step"] == 30 and after["held_out"]["uk"]["coarse"] < before["coarse"]
    old, new = read_container(model)["model"], read_container(out)["model"]
    assert old.keys() == new.keys()
    changed = {name for name in old if not torch.equal(old[name], new[name])}
    assert changed and all(name.startswith("mel_stage.") for name in changed)
    assert any("mu_stage" in name for name in changed) and any("decoder" in name for name in changed)
    assert load_checkpoint(out).step == 7

    (out.parent / "STOP").touch()
    lines, status = run_script("finetune_mel_stage.py", model, annotations.parent, out, "--steps", 30, *flags)
    assert status == 0 and json.loads(lines[-1])["step"] == 1
