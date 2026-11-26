"""Fit the score fusion on Dev and evaluate on archived ASVspoof CNN scores."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from src.evaluation.metrics import compute_all_metrics
from src.review_policy import ReviewPolicy
from sklearn.metrics import roc_auc_score, roc_curve

KEYS = ["utt_id", "true_label", "attack_id"]
REVIEW_TARGET = 0.05


def paired_scores(root: Path, relative_path: str) -> pd.DataFrame:
    def read(mode):
        return pd.read_csv(root / mode / relative_path, usecols=KEYS + ["logit", "score"],
                           float_precision="round_trip")

    raw, trimmed = read("raw"), read("trimmed")
    paired = raw.merge(trimmed, on=KEYS, suffixes=("_raw", "_trimmed"), validate="one_to_one")
    if len(paired) != len(raw) or len(paired) != len(trimmed) or not paired.utt_id.is_unique:
        raise ValueError("Raw and trimmed scores must cover identical recordings and labels.")
    if not np.isfinite(paired.filter(regex=r"^(logit|score)_").to_numpy()).all():
        raise ValueError("The archived scores contain non-finite values.")
    return paired


def fit_logistic(features, labels):
    class_weights = np.where(labels == 1, 0.5 / sum(labels == 1), 0.5 / sum(labels == 0))

    def objective(params):
        linear = features @ params[:2] + params[2]
        loss = class_weights @ (np.logaddexp(0, linear) - labels * linear)
        penalty = 0.002 * (params[:2] @ params[:2])
        residual = class_weights * (expit(linear) - labels)
        gradient = np.r_[features.T @ residual + 0.004 * params[:2], residual.sum()]
        return loss + penalty, gradient

    result = minimize(objective, [1.0, 0.0, 0.0], method="BFGS", jac=True)
    if not result.success:
        raise RuntimeError(f"Logistic fusion fitting failed: {result.message}")
    return tuple(float(value) for value in result.x)


def review_cutoffs(labels, scores):
    genuine = np.sort(scores[labels == 0])[::-1]
    spoof = np.sort(scores[labels == 1])
    upper = float(np.nextafter(genuine[int(len(genuine) * REVIEW_TARGET)], np.inf))
    lower = float(spoof[int(len(spoof) * REVIEW_TARGET)])
    return min(lower, upper), max(lower, upper)


def fit_policy(dev: pd.DataFrame, seed: int = 42):
    speakers = np.random.default_rng(seed).permutation(sorted(dev.speaker_id.unique()))
    validation = dev.speaker_id.isin(speakers[: len(speakers) // 3]).to_numpy()
    features = dev[["logit_raw", "logit_trimmed"]].to_numpy()
    labels = dev.true_label.to_numpy()
    if set(labels[validation]) != {0, 1} or set(labels[~validation]) != {0, 1}:
        raise ValueError("Both development cohorts must contain genuine and synthetic examples.")

    candidates = {"raw_only": (1.0, 0.0, 0.0)}
    for trim_weight in (0.1, 0.2, 0.3, 0.4, 0.5):
        candidates[f"blend_{trim_weight:g}"] = (1.0 - trim_weight, trim_weight, 0.0)
    candidates["fitted_logistic"] = fit_logistic(features[~validation], labels[~validation])

    val_labels = labels[validation]
    raw_val, trimmed_val = features[validation].T
    val_scores = {name: expit(params[2] + params[0] * raw_val + params[1] * trimmed_val)
                  for name, params in candidates.items()}
    auc = {name: float(roc_auc_score(val_labels, scores)) for name, scores in val_scores.items()}
    selected = max(auc, key=auc.get)
    scores = val_scores[selected]
    binary_cutoff = compute_all_metrics(val_labels, scores)["operating_threshold"]
    policy = ReviewPolicy(*candidates[selected], binary_cutoff, *review_cutoffs(val_labels, scores))
    return policy, {
        "seed": seed,
        "fit_recordings": int((~validation).sum()),
        "validation_recordings": int(validation.sum()),
        "fit_speakers": sorted(dev.loc[~validation, "speaker_id"].unique().tolist()),
        "validation_speakers": sorted(dev.loc[validation, "speaker_id"].unique().tolist()),
        "validation_genuine": int(sum(val_labels == 0)),
        "validation_spoof": int(sum(val_labels == 1)),
        "selected_model": selected,
        "candidates": {name: {"parameters": params, "validation_roc_auc": auc[name]}
                       for name, params in candidates.items()},
        "target_per_class_decisive_error": REVIEW_TARGET,
        "validation_review": review_metrics(val_labels, scores, policy.lower_cutoff, policy.upper_cutoff),
        "raw_validation_cutoffs": review_cutoffs(val_labels, dev.score_raw.to_numpy()[validation]),
    }


def review_predictions(scores, lower, upper):
    return np.where(scores >= upper, 1, np.where(scores < lower, 0, -1))


def review_metrics(labels, scores, lower, upper):
    decisions = review_predictions(scores, lower, upper)
    matrix = []
    for label in (0, 1):
        actual = decisions[labels == label]
        matrix.append([int(sum(actual == state)) for state in (0, -1, 1)])
    (tn, genuine_reviews, fp), (fn, spoof_reviews, tp) = matrix
    genuine_total = tn + genuine_reviews + fp
    spoof_total = fn + spoof_reviews + tp
    return {
        "lower_cutoff": float(lower),
        "upper_cutoff": float(upper),
        "genuine_flag_rate": fp / genuine_total,
        "spoof_low_score_rate": fn / spoof_total,
        "genuine_review_rate": genuine_reviews / genuine_total,
        "spoof_review_rate": spoof_reviews / spoof_total,
        "review_rate": (genuine_reviews + spoof_reviews) / len(labels),
        "matrix": matrix,
    }


def audit_placement(path, policy, raw_cutoff):
    source = pd.read_csv(path, float_precision="round_trip")
    index = ["utt_id", "label", "speech_sha256", "background_type", "leading_seconds"]
    wide = source.pivot(index=index, columns="model", values="score").reset_index()
    if not np.isfinite(wide[["raw", "trimmed"]]).to_numpy().all():
        raise ValueError("The placement audit must have a score from both CNNs per condition.")
    eps = np.finfo(np.float32).eps
    wide["fused"] = policy.score(logit(wide.raw.clip(eps, 1 - eps)),
                                 logit(wide.trimmed.clip(eps, 1 - eps)))
    wide["raw_binary"] = (wide.raw >= raw_cutoff).astype(int)
    wide["fused_binary"] = (wide.fused >= policy.binary_cutoff).astype(int)
    wide["fused_review"] = review_predictions(wide.fused, policy.lower_cutoff, policy.upper_cutoff)
    rows = []
    for (background, label), frame in wide.groupby(["background_type", "label"]):
        for field in ("raw_binary", "fused_binary", "fused_review"):
            pairs = frame.pivot(index=["utt_id", "speech_sha256"], columns="leading_seconds", values=field)
            for position in (0.1, 0.9):
                paired = pairs[[0.5, position]].dropna()
                rows.append({"background": background, "label": int(label), "decision_rule": field,
                             "leading_seconds": position, "pairs": len(paired),
                             "change_rate": float((paired[position] != paired[0.5]).mean())})
    return wide, pd.DataFrame(rows)


def plot_results(labels, scores, results, output):
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig, (roc, matrix) = plt.subplots(1, 2, figsize=(10, 4.1))
        for name, color in (("Raw CNN", "#516580"), ("Fused CNN scores", "#006f68")):
            fpr, tpr, _ = roc_curve(labels, scores[name])
            roc.plot(fpr, tpr, label=name, color=color, linewidth=2)
        roc.plot([0, 1], [0, 1], "--", color="#aab1b9", linewidth=0.8)
        roc.set(xlabel="Genuine clips flagged", ylabel="Synthetic clips detected", title="ROC on official Eval")
        roc.legend(loc="lower right", fontsize=8)
        cm = np.asarray(results["fused_review"]["matrix"])
        rates = cm / cm.sum(axis=1, keepdims=True)
        matrix.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        matrix.set_xticks(range(3), ["Low score", "Review", "Flagged"])
        matrix.set_yticks(range(2), ["Genuine", "Synthetic"])
        matrix.set_title("Fusion review decisions")
        for (row, col), rate in np.ndenumerate(rates):
            matrix.text(col, row, f"{cm[row,col]:,}\n{rate:.1%}", ha="center", va="center",
                        color="white" if rate >= 0.55 else "#142940")
        fig.tight_layout()
        fig.savefig(output / "heldout_comparison.png", dpi=180)
        plt.close(fig)


def run(root: Path, output: Path, *, include_placement: bool = True):
    dev = paired_scores(root, "dev_scores.csv")
    manifest = pd.read_csv(root / "raw" / "manifest_dev.csv", usecols=["utt_id", "speaker_id"])
    dev = dev.merge(manifest, on="utt_id", how="left", validate="one_to_one")
    if dev.speaker_id.isna().any():
        raise ValueError("Development scores must have speaker IDs in the manifest.")
    policy, fit = fit_policy(dev)
    output.mkdir(parents=True, exist_ok=True)
    (output / "review_policy.json").write_text(
        json.dumps({"policy": asdict(policy), "development": fit}, indent=2) + "\n", encoding="utf-8"
    )

    heldout = paired_scores(root, "heldout/eval_scores.csv")
    labels = heldout.true_label.to_numpy()
    if set(dev.utt_id) & set(heldout.utt_id):
        raise ValueError("Development and evaluation recording IDs overlap.")
    raw_cutoff = json.loads((root / "raw" / "heldout" / "eval_metrics.json").read_text())["applied_fixed_threshold"]
    fused = policy.score(heldout.logit_raw, heldout.logit_trimmed).to_numpy()
    raw = heldout.score_raw.to_numpy()
    result = {
        "raw_binary": compute_all_metrics(labels, raw, raw_cutoff),
        "fused_binary": compute_all_metrics(labels, fused, policy.binary_cutoff),
        "raw_review": review_metrics(labels, raw, *fit["raw_validation_cutoffs"]),
        "fused_review": review_metrics(labels, fused, policy.lower_cutoff, policy.upper_cutoff),
    }
    (output / "heldout_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    heldout["raw_decision"] = (raw >= raw_cutoff).astype(int)
    heldout["review_decision"] = review_predictions(fused, policy.lower_cutoff, policy.upper_cutoff)
    breakdown = heldout.groupby(["attack_id", "true_label"], as_index=False).agg(
        recordings=("utt_id", "size"), raw_flags=("raw_decision", "sum"),
        low_scores=("review_decision", lambda x: int((x == 0).sum())),
        reviews=("review_decision", lambda x: int((x == -1).sum())),
        flags=("review_decision", lambda x: int((x == 1).sum())),
    )
    breakdown.to_csv(output / "heldout_by_attack.csv", index=False)
    if include_placement:
        _, placement = audit_placement(root / "placement" / "placement_scores.csv", policy, raw_cutoff)
        placement.to_csv(output / "placement_comparison.csv", index=False)
    plot_results(labels, {"Raw CNN": raw, "Fused CNN scores": fused}, result, output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/subset_fusion"))
    parser.add_argument("--skip-placement", action="store_true",
                        help="Run benchmark evaluation before the placement audit is available")
    args = parser.parse_args()
    print(json.dumps(run(args.results_root, args.output_dir, include_placement=not args.skip_placement), indent=2))
