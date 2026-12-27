"""Input manifests of a model that learns Czech, and English if --english is given: recordings in the voice of Siren next to her Ukrainian ones.

    python scripts/build_languages_data.py --czech czech.jsonl --ukrainian ukrainian.jsonl --notes notes.exe \
        [--english english.jsonl] --base-config runs/acoustic/config.json --output data/czech

Rows of --czech and --english: {"text", "audio", "held"}; of --ukrainian: {"id", "text", "audio", "tag", "held"} (audio: 24 kHz mono).
Writes manifests/<split>.jsonl for `liltts prepare`, config.json, styles.json, focus.json (empty: no word is marked) and notes.jsonl. Set LILTTS_NOTES to the
last one for `liltts annotate`. The new languages have no tag: the emotion of the recordings is not Siren's.
Held-out rows are divided between validation and test; a sentence never occurs in two splits.
"""

import argparse
import json
import subprocess
from pathlib import Path

from liltts.text import SYMBOL_COUNTS, SYMBOL_ID


def read(path):
    base = Path(path).resolve().parent
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        row["audio"] = str((base / row["audio"]).resolve())
    return rows


def notes_of(program, language, texts):
    if any("\n" in text for text in texts):
        raise ValueError("a text must be one line")
    said = subprocess.run([program, language], input="\n".join(texts) + "\n", capture_output=True, encoding="utf-8", check=True)
    notes = [json.loads(line) for line in said.stdout.splitlines()]
    if len(notes) != len(texts):
        raise ValueError(f"{len(texts)} texts gave {len(notes)} readings")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("czech", "ukrainian", "notes", "base-config", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--english")
    args = parser.parse_args()
    output = Path(args.output)
    (output / "manifests").mkdir(parents=True, exist_ok=True)
    czech, ukrainian = read(args.czech), read(args.ukrainian)

    english = read(args.english) if args.english else []
    readings = {}
    for language, rows in (("cs", czech), ("en", english)):
        for number, row in enumerate(rows):
            row["id"] = f"{language}-{number:05d}"
        texts = list(dict.fromkeys(row["text"] for row in rows))
        if texts:
            readings.update(zip(texts, notes_of(args.notes, language, texts)))
    silent = [text for text, notes in readings.items() if notes is None]
    unknown = sorted({s for notes in readings.values() if notes for s in notes["symbols"] if s not in SYMBOL_ID})
    if unknown:
        raise ValueError(f"the model has no symbols for: {' '.join(unknown)}")

    splits, styles, place = {"train": [], "validation": [], "test": []}, {}, {}
    rows = czech + english + ukrainian
    held = {row["text"] for row in rows if row.get("held")}
    for row in rows:
        if row["text"] in silent:
            continue
        if row["text"] not in place:
            place[row["text"]] = ("validation", "test")[len(place) % 2] if row["text"] in held else "train"
        key = row["id"]
        splits[place[row["text"]]].append({"id": key, "text": row["text"], "voice_id": "Siren", "audio": row["audio"]})
        if row.get("tag", "neutral") != "neutral":
            styles[key] = row["tag"]
    if len({row["id"] for rows in splits.values() for row in rows}) != sum(map(len, splits.values())):
        raise ValueError("two rows have the same id")

    def write(path, text):
        (output / path).write_text(text, encoding="utf-8", newline="\n")

    for split, chosen in splits.items():
        write(f"manifests/{split}.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen))
    write("notes.jsonl", "".join(json.dumps({"text": text, **notes}, ensure_ascii=False) + "\n"
                                 for text, notes in readings.items() if notes))
    config = json.loads(Path(args.base_config).read_text(encoding="utf-8"))
    write("config.json", json.dumps({**config, "symbol_count": SYMBOL_COUNTS[2 if english else 1]}, indent=2, ensure_ascii=False))
    write("styles.json", json.dumps(styles, ensure_ascii=False))
    write("focus.json", "{}")
    print({split: len(rows) for split, rows in splits.items()}, "tagged:", len(styles), "without sounds:", len(silent))


if __name__ == "__main__":
    main()
