"""Export training curves, generation comparisons and forgetting metrics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .evaluate_base import write_json


def read_rows(path):
    # Unicode line separators can occur inside GSM8K question strings.
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def export(fig, directory, name):
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def curves(root, figures):
    rows = read_rows(root / "metrics.jsonl")
    series = {split: [r for r in rows if r["split"] == split] for split in ("train", "train_sample", "val")}
    definitions = [
        ("loss", "Assistant cross-entropy", [("train", "loss", "Train"), ("val", "loss", "Val")]),
        ("learning_rate", "Learning rate", [("train", "learning_rate", "AdamW")]),
        ("val_accuracy", "Val accuracy", [("val", f"{k}_accuracy", k.title())
                                         for k in ("answer", "strict", "flexible")]),
        ("format_valid", "Format validity", [("train_sample", "format_valid_rate", "Train (500)"),
                                              ("val", "format_valid_rate", "Val")]),
        ("strict_accuracy", "Strict accuracy", [("train_sample", "strict_accuracy", "Train (500)"),
                                                 ("val", "strict_accuracy", "Val")]),
    ]
    for name, label, lines in definitions:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for i, (split, key, legend) in enumerate(lines):
            points = series[split]
            ax.plot([r["step"] for r in points], [r[key] for r in points], label=legend,
                    linestyle=["-", "--", "-."][i], marker="o" if split != "train" else None, ms=3)
        ax.set(xlabel="Optimizer step", ylabel=label)
        if name not in ("loss", "learning_rate"):
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=0.2)
        if len(lines) > 1:
            ax.legend()
        export(fig, figures, name)


def compare(root, figures):
    evaluation = root / "evaluation"
    runs = {"Base 4-shot": root.parent / "gsm8k-base-chat-fineweb",
            "Base zero-shot": evaluation / "base_zero_shot", "SFT zero-shot": evaluation / "test"}
    table = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, path in runs.items():
        rows = read_rows(path / "predictions.jsonl")
        summary = json.loads((path / "summary.json").read_text())
        if [r["index"] for r in rows] != list(range(1319)):
            raise ValueError(f"Incomplete test results in {path}")
        lengths = [r["answer_tokens"] for r in rows]
        table.append({"model": label, **{k: summary[k] for k in (
            "total", "answer_accuracy", "strict_accuracy", "flexible_accuracy", "format_valid_rate",
            "mean_answer_tokens", "length_limit_rate")}, "median_tokens": np.median(lengths),
            "p95_tokens": np.percentile(lengths, 95)})
        ax.hist(lengths, bins=np.arange(0, 321, 16), histtype="step", linewidth=2, label=label)
    ax.set(xlabel="Generated tokens (including EOS)", ylabel="GSM8K test questions")
    ax.legend()
    export(fig, figures, "answer_lengths")
    with (root / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    ppl = json.loads((evaluation / "ppl" / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 4))
    for offset, stage in [(-0.18, "base"), (0.18, "sft")]:
        bars = ax.bar(np.arange(len(ppl)) + offset, [v[stage]["ppl"] for v in ppl.values()],
                      width=0.36, label="Base" if stage == "base" else "SFT")
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks(range(len(ppl)), list(ppl))
    ax.set_ylabel("Full validation perplexity")
    ax.margins(y=0.2)
    ax.legend()
    export(fig, figures, "forgetting")
    write_json(root / "final_metrics.json", {"test": table, "ppl": ppl,
               "train": json.loads((evaluation / "train" / "summary.json").read_text())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--curves-only", action="store_true")
    args = parser.parse_args()
    figures = args.run / "figures"
    figures.mkdir(exist_ok=True)
    curves(args.run, figures)
    if not args.curves_only:
        compare(args.run, figures)


if __name__ == "__main__":
    main()
