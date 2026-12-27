"""Czech in the training: its sounds, its ready notes, and growing out of a Ukrainian model."""

import json
from types import SimpleNamespace

import pytest
import torch

from liltts import text, trainer
from liltts.config import Config
from liltts.recogniser import SYMBOL_LABEL


def test_every_czech_sound_starts_from_a_ukrainian_one_and_has_a_label():
    assert text.SYMBOL_COUNTS == (116, 156, 198) and all(near in text.UKRAINIAN_SYMBOLS for _, near in text.ADDED_SOUNDS)
    assert [SYMBOL_LABEL["en/" + s] for s in ("θ", "ɝ", "p", "tʃ", "ʃ")] == ["θ", "ɜː", "p", "tʃ", "ʃ"]
    assert SYMBOL_LABEL["cs/ř"] == "r̝" and SYMBOL_LABEL["cs/ř̥"] == "r̝̊" and SYMBOL_LABEL["cs/p"] == "p"


def test_notes_made_elsewhere_are_used_and_other_texts_are_read_here(tmp_path, monkeypatch):
    row = {"text": "Tři.", "symbols": ["<bos>", "cs/t", "cs/ř̥", "cs/i", ".", "<eos>"], "stress": [0, 0, 0, 1, 0, 0]}
    (tmp_path / "notes.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setenv(text.NOTES_VARIABLE, str(tmp_path / "notes.jsonl"))
    said = text.phonemize("Tři.")
    assert said.symbols == row["symbols"] and said.stress == row["stress"]
    assert said.ids[1] == text.SYMBOL_ID["cs/t"]
    assert "cs/t" not in text.phonemize("Три.", auto_stress=False).symbols


def test_a_model_has_the_ukrainian_sounds_or_all():
    assert Config().symbol_count == 116 and Config(symbol_count=198).symbol_count == 198
    with pytest.raises(ValueError):
        Config(symbol_count=120)


def small(sounds):
    config = Config(symbol_count=sounds, model_width=16, attention_heads=2, block_inner_width=16, text_blocks=1,
                    prosody_blocks=1, acoustic_blocks=1, timing_width=8)
    recipe = {**{name: 1 for name in trainer.RECIPE_FLAGS}, "adversarial_from": 10, "loss_weights": {}}
    return config, recipe


def test_new_sounds_start_from_their_ukrainian_ones_and_the_old_ones_stay():
    torch.manual_seed(0)
    old, recipe = small(116)
    table = torch.randn(116, 16)
    state = {trainer.SYMBOL_TABLE: table}

    class Side:
        def __init__(self):
            self.table = torch.zeros(198, 16)

        def ordered(self):
            return [(trainer.SYMBOL_TABLE, self.table)]

    side = Side()
    run = SimpleNamespace(side=side, config=small(198)[0], recipe={}, step=0)
    checkpoint = {"config": old.to_dict(), "model_side_tensors": state, "step": 5, "recipe": recipe, "datasets": [],
                  "frontend": "x", "annotation": "y"}
    trainer.branch(run, None, checkpoint, other_data=True)
    assert torch.equal(side.table[:116], table)
    for number, near in text.NEAR_ID.items():
        assert torch.equal(side.table[number], table[near])
    assert run.recipe["started_from"]["loaded"]["new_sounds"] == 82 and run.step == 5
    run.config, checkpoint["config"] = small(116)[0], small(156)[0].to_dict()
    with pytest.raises(ValueError, match="only add"):
        trainer.branch(run, None, checkpoint, other_data=True)


def test_the_data_of_the_trial(tmp_path, monkeypatch):
    from scriptkit import run

    program = tmp_path / "notes"
    program.write_text('#!/bin/sh\nwhile read -r line; do case "$line" in ...) echo null;; *) echo \'{"symbols": ["<bos>", '
                       '"cs/a", "<eos>"], "stress": [0, 1, 0]}\';; esac; done\n', encoding="utf-8")
    program.chmod(0o755)
    czech = [{"text": "Ano.", "audio": "1.wav"}, {"text": "Ano.", "audio": "2.wav", "held": True}, {"text": "...", "audio": "3.wav"},
             {"text": "A.", "audio": "4.wav"}]
    ukrainian = [{"id": "sad_1", "text": "Так.", "audio": "u.wav", "tag": "sad"},
                 {"id": "neutral_1", "text": "Ні.", "audio": "n.wav", "tag": "neutral"}]
    for name, rows in (("cs", czech), ("uk", ukrainian)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "base.json").write_text(json.dumps(Config().to_dict()), encoding="utf-8")
    run("build_languages_data.py", "--czech", tmp_path / "cs.jsonl", "--ukrainian", tmp_path / "uk.jsonl", "--notes", program,
               "--base-config", tmp_path / "base.json", "--output", tmp_path / "out")
    rows = {split: [json.loads(line) for line in open(tmp_path / f"out/manifests/{split}.jsonl", encoding="utf-8")]
            for split in ("train", "validation", "test")}
    assert [r["text"] for r in rows["validation"]] == ["Ano.", "Ano."] and rows["test"] == []
    assert [r["text"] for r in rows["train"]] == ["A.", "Так.", "Ні."]
    assert json.load(open(tmp_path / "out/styles.json")) == {"sad_1": "sad"}
    assert Config.from_dict(json.load(open(tmp_path / "out/config.json"))).symbol_count == 156


def test_only_the_new_sounds_take_larger_steps():
    from test_trainer import recipe_for
    from trainkit import lively, small_config, synthetic_batch

    config = small_config(symbol_count=198)
    batch = synthetic_batch(config)
    batch["symbol_ids"][batch["symbol_ids"] == batch["symbol_ids"][0, 1]] = text.SYMBOL_ID["en/θ"]

    def step(*flags):
        torch.manual_seed(0)
        run = trainer.Trainer(config, recipe_for(*flags))
        lively(run.side)
        run.side.eval()                             # no dropout: both runs must see the same
        table = dict(run.side.ordered())[trainer.SYMBOL_TABLE]
        before = table.detach().clone()
        torch.manual_seed(3)
        run.update(batch)
        return table.detach() - before

    usual, larger = step(), step("--added-sounds-rate", "20")
    assert torch.equal(usual[:116], larger[:116])
    assert usual[text.SYMBOL_ID["en/θ"]].abs().max() > 0
    assert torch.allclose(larger[116:], 20 * usual[116:], atol=2e-5)
