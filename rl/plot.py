"""Plot GRPO diagnostics and compare to the paired SFT and base evaluations."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sft.evaluate_base import write_json


def read(path):
    return json.loads(path.read_text())


def curves(run):
    # Replayed steps after a crash supersede earlier observations.
    history = {}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        history[row["step"]] = row
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    panels = [
        ("train/reward_mean", "Mean strict reward"),
        ("val/strict_accuracy", "Validation accuracy"),
        ("train/kl_to_sft", "Sampled KL to frozen SFT"),
        ("train/entropy", "Policy entropy (nats)"),
        ("train/response_length", "Mean response length (tokens)"),
        ("train/mixed_group_rate", "Groups with mixed rewards"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, panels):
        x = sorted(i for i, r in history.items() if key in r)
        y = [history[i][key] for i in x]
        ax.plot(x, y, color="#126b70" if key.startswith("train") else "#bd5125",
                marker="o" if len(x) < 40 else None, markersize=4)
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
        if key == "val/strict_accuracy":
            ax.axhline(y[0], linestyle="--", color="gray", label="SFT")
            ax.legend()
    fig.supxlabel("Rollout step")
    fig.savefig(figures / "grpo.png", dpi=180)
    plt.close(fig)


def compare(run):
    sft = Path(read(run / "config.json")["checkpoint"]).parent
    baseline = read(sft / "final_metrics.json")["test"]
    prior = read(sft / "evaluation/ppl/summary.json")
    current = read(run / "evaluation/ppl/summary.json")
    test = read(run / "evaluation/test/summary.json")
    rows = []
    for label, stage in (("Base 4-shot", "base"), ("SFT zero-shot", "sft"), ("GRPO zero-shot", "rl")):
        metrics = test if stage == "rl" else next(r for r in baseline if r["model"] == label)
        row = {"model": label, **{k: metrics[k] for k in (
            "total", "strict_accuracy", "flexible_accuracy", "format_valid_rate", "mean_answer_tokens")}}
        for corpus in ("TinyStories", "FineWeb-Edu"):
            result = current[corpus] if stage == "rl" else prior[corpus][stage]
            row[corpus+"_ppl"] = result["ppl"]
        rows.append(row)
    with (run / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_json(run / "final_metrics.json", dict(best_step=test["step"], comparison=rows))
    print(*rows, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    curves(args.run)
    compare(args.run)
