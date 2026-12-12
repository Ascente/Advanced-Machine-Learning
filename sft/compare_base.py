"""Check paired GSM8K evaluations and export the comparison table."""

import csv
import json
from pathlib import Path
import argparse

from .evaluate_base import summarize
from .verifier import chat_answer, score, score_chat, strict_answer


def compare(root, chat=False):
    prefix = "gsm8k-base-chat" if chat else "gsm8k-base"
    extract = chat_answer if chat else strict_answer
    grade = score_chat if chat else score
    table = []
    protocol = None
    questions = None
    for name in ("tinystories", "fineweb"):
        run = root / f"{prefix}-{name}"
        config = json.loads((run / "config.json").read_text())
        settings = {k: v for k, v in config.items() if not k.startswith("checkpoint")}
        if protocol is not None and protocol != settings:
            raise ValueError("Mismatched evaluation settings")
        protocol = settings
        rows = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
        if [row["index"] for row in rows] != list(range(config["size"])):
            raise ValueError(f"Incomplete or duplicated predictions in {run}")
        items = [(row["question"], row["reference"]) for row in rows]
        if questions is not None and questions != items:
            raise ValueError("Mismatched test questions or references")
        questions = items
        for row in rows:
            gold = extract(row["reference"])
            expected = grade(row["output"], gold)
            if row["gold"] != gold or any(row[k] != v for k, v in expected.items()):
                raise ValueError(f"Score mismatch in {run} at {row['index']}")
        metrics = summarize(rows)
        if metrics != json.loads((run / "summary.json").read_text()):
            raise ValueError(f"Summary mismatch in {run}")
        table.append({"model": name, **metrics})

    path = root / f"{prefix}-comparison.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    temporary.replace(path)
    print(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    compare(args.root, args.chat)
