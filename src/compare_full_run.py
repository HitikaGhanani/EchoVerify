"""Compare two raw CNN runs on identical official Eval recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve

from src.evaluation.metrics import compute_all_metrics


def compare(baseline: Path, candidate: Path, output: Path) -> pd.DataFrame:
    keys = ["utt_id", "attack_id", "true_label"]
    frames = []
    thresholds = []
    for directory in (baseline, candidate):
        records = json.loads((directory / "eval_metrics.json").read_text(encoding="utf-8"))
        if records["split"] != "eval":
            raise ValueError(f"Expected Eval scores in {directory}")
        frames.append(pd.read_csv(directory / "eval_scores.csv", usecols=keys + ["score"],
                                  float_precision="round_trip"))
        thresholds.append(records["applied_fixed_threshold"])

    scores = frames[0].merge(frames[1], on=keys, suffixes=("_baseline", "_candidate"), validate="one_to_one")
    if not len(scores) == len(frames[0]) == len(frames[1]) or not scores.utt_id.is_unique:
        raise ValueError("The runs must cover the same unique Eval recordings, labels, and attacks.")

    output.mkdir(parents=True, exist_ok=True)
    labels = scores.true_label.to_numpy()
    rows = []
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    for name, values, threshold in (
        ("Raw CNN (subset training)", scores.score_baseline, thresholds[0]),
        ("Raw CNN (full training)", scores.score_candidate, thresholds[1]),
    ):
        metrics = compute_all_metrics(labels, values, threshold)
        rows.append({
            "model": name,
            "eval_recordings": len(scores),
            "threshold": threshold,
            **{key: metrics[key] for key in (
                "roc_auc", "eer", "accuracy", "f1", "genuine_speech_fpr", "spoof_fnr",
            )},
            **metrics["confusion_matrix"],
        })
        fpr, tpr, _ = roc_curve(labels, values)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC {metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set(xlabel="Genuine clips flagged", ylabel="Synthetic clips detected",
           title="EchoVerify on official ASVspoof Eval")
    ax.legend(loc="lower right")
    fig.savefig(output / "roc_comparison.png", dpi=170)
    plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(output / "metrics_comparison.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("results/raw/heldout"))
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(compare(args.baseline, args.candidate, args.output_dir).to_string(index=False))
