"""Extended background placement audit for EchoVerify.

Runs two parallel evaluation tracks on the same constructed variants:

  CONTROLLED-INPUT TRACK
  ----------------------
  Three CNN models (subset-raw, full-raw, full-trimmed) and a controlled-input
  fusion column score each constructed 4-second variant directly, bypassing
  AudioPreprocessor trimming.  The placement is the only variable; the model
  sees exactly the waveform that was built.  Labels: subset-raw, full-raw,
  full-trimmed, controlled-input-fusion.
  Output files: cnn_scores.csv, cnn_summary.csv,
                controlled_fusion_scores.csv, controlled_fusion_summary.csv.

  DEPLOYED-APP TRACK
  ------------------
  The same constructed variants are passed as WAV bytes to
  ReviewPredictor.predict(), which runs the full AudioPreprocessor pipeline
  (resampling, silence trimming, cropping, zero-padding) before scoring --
  exactly as the Streamlit app does.  Because low-energy background edges are
  typically trimmed, this track shows whether placement sensitivity survives
  the app's preprocessing.
  Output files: app_scores.csv, app_summary.csv.

Clip selection, audio construction, and noise donors are identical to
placement_experiment.py.  Centered placement (0.5 s leading) is the reference
for all flip and transition rates.

Usage (HiPerGator, full audit):
    python -m src.placement_audit \\
        --data-root /path/to/LA \\
        --subset-raw-ckpt  checkpoints/raw/best_model.pt \\
        --full-raw-ckpt    checkpoints/full_training/raw/best_model.pt \\
        --full-trimmed-ckpt checkpoints/full_training/trimmed/best_model.pt \\
        --full-policy      results/full_training/fusion/review_policy.json \\
        --output-dir       results/placement_audit \\
        --per-class 100 --batch-size 32

Smoke test (local, no dataset or real checkpoints needed):
    python -m src.placement_audit --smoke-test \\
        --output-dir results/placement_audit_smoke --per-class 3
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocessing import AudioPreprocessor, PreprocessConfig, compute_silence_boundaries
from src.data.protocol import ASVSpoofProtocol
from src.models.cnn import EchoVerifyCNN
from src.predict import EchoVerifyPredictor, ReviewPredictor
from src.review_policy import ReviewPolicy

SAMPLE_RATE = 16_000
SPEECH_SAMPLES = 3 * SAMPLE_RATE       # 48 000 samples
BACKGROUND_SAMPLES = SAMPLE_RATE       # 16 000 samples
TOTAL_SAMPLES = 4 * SAMPLE_RATE        # 64 000 samples
POSITIONS = (0.1, 0.5, 0.9)
REFERENCE_POSITION = 0.5
OUTCOME_ORDER = {
    "Low synthetic score": 0,
    "Needs review": 1,
    "Synthetic cues flagged": 2,
}


# ---------------------------------------------------------------------------
# Audio construction (unchanged from placement_experiment.py)
# ---------------------------------------------------------------------------

def make_variant(
    speech: np.ndarray,
    background: np.ndarray,
    leading_seconds: float,
) -> np.ndarray:
    """Return a 4-second clip with speech starting at leading_seconds."""
    if len(speech) != SPEECH_SAMPLES or len(background) != BACKGROUND_SAMPLES:
        raise ValueError(
            f"Expected {SPEECH_SAMPLES} speech and {BACKGROUND_SAMPLES} "
            "background samples."
        )
    left = round(leading_seconds * SAMPLE_RATE)
    variant = np.concatenate(
        (background[:left], speech, background[left:])
    ).astype(np.float32)
    assert len(variant) == TOTAL_SAMPLES
    assert np.array_equal(variant[left : left + SPEECH_SAMPLES], speech)
    return variant


# ---------------------------------------------------------------------------
# Noise donor collection (unchanged from placement_experiment.py)
# ---------------------------------------------------------------------------

def collect_noise(
    train_df: pd.DataFrame,
    preprocessor: AudioPreprocessor,
    output: Path,
    seed: int,
    top_db: float,
    noise_dbfs: float,
    count: int,
) -> list[np.ndarray]:
    """Return real low-energy background segments from training bona fide audio."""
    donors: list[np.ndarray] = []
    records: list[dict] = []
    target_rms = 10 ** (noise_dbfs / 20)
    candidates = train_df[train_df.label == 0].sample(frac=1, random_state=seed)
    for row in candidates.itertuples():
        audio, sr = preprocessor.load_audio(row.audio_path)
        audio = preprocessor.resample(audio, sr)
        start, end, _ = compute_silence_boundaries(audio, SAMPLE_RATE, top_db)
        for side, edge in (
            ("leading", audio[:start]),
            ("trailing", audio[end:]),
        ):
            if len(edge) < BACKGROUND_SAMPLES:
                continue
            noise = (
                edge[:BACKGROUND_SAMPLES]
                if side == "leading"
                else edge[-BACKGROUND_SAMPLES:]
            )
            rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
            if not np.isfinite(rms) or rms <= 1e-8:
                continue
            scaled = (noise * (target_rms / rms)).astype(np.float32)
            if float(np.abs(scaled).max()) > 0.1:
                continue
            noise_id = len(donors)
            sf.write(
                output / f"noise_donor_{noise_id}.wav",
                scaled, SAMPLE_RATE, subtype="FLOAT",
            )
            records.append({
                "noise_id": noise_id,
                "utt_id": row.utt_id,
                "speaker_id": row.speaker_id,
                "split": "train",
                "side": side,
                "original_rms": rms,
                "target_dbfs": noise_dbfs,
                "sha256": hashlib.sha256(scaled.tobytes()).hexdigest(),
            })
            donors.append(scaled)
            break
        if len(donors) == count:
            break
    if not donors:
        raise RuntimeError(
            "No usable one-second background donors found in training audio."
        )
    pd.DataFrame(records).to_csv(output / "noise_donors.csv", index=False)
    print(f"Found {len(donors)} background donors from training bona fide audio.",
          flush=True)
    return donors


# ---------------------------------------------------------------------------
# Speech clip selection (unchanged from placement_experiment.py)
# ---------------------------------------------------------------------------

def select_speech(
    eval_df: pd.DataFrame,
    preprocessor: AudioPreprocessor,
    per_class: int,
    seed: int,
    top_db: float,
    output: Path,
) -> list[tuple]:
    """Return (row, speech_array, within_class_index) for eligible eval clips."""
    selected: list[tuple] = []
    scanned: list[dict] = []
    for label in (0, 1):
        accepted = 0
        candidates = eval_df[eval_df.label == label].sample(frac=1, random_state=seed)
        for row in candidates.itertuples():
            audio, sr = preprocessor.load_audio(row.audio_path)
            audio = preprocessor.resample(audio, sr)
            start, end, _ = compute_silence_boundaries(audio, SAMPLE_RATE, top_db)
            eligible = (
                end - start >= SPEECH_SAMPLES and np.all(np.isfinite(audio))
            )
            scanned.append({
                "utt_id": row.utt_id,
                "label": label,
                "attack_id": row.attack_id,
                "eligible": bool(eligible),
                "retained_seconds": (end - start) / SAMPLE_RATE,
            })
            if not eligible:
                continue
            speech = audio[start : start + SPEECH_SAMPLES].copy()
            selected.append((row, speech, accepted))
            accepted += 1
            if accepted == per_class:
                break
        if accepted < per_class:
            raise RuntimeError(
                f"Only {accepted} eligible clips for class {label}; "
                f"requested {per_class}."
            )
    pd.DataFrame(scanned).to_csv(output / "eligibility_screen.csv", index=False)
    return selected


# ---------------------------------------------------------------------------
# Variant builder
# ---------------------------------------------------------------------------

def build_all_variants(
    selected: list[tuple],
    donors: list[np.ndarray],
) -> tuple[list[tuple], list[np.ndarray]]:
    """Cross-product of clips x backgrounds x positions.

    Returns:
        descriptions: list of (row, background_type, leading, noise_id, sha256)
        variants:     matching list of 4-second numpy arrays
    """
    descriptions: list[tuple] = []
    variants: list[np.ndarray] = []
    for row, speech, within_class_index in selected:
        noise_id = within_class_index % len(donors)
        backgrounds = {
            "zeros": np.zeros(BACKGROUND_SAMPLES, dtype=np.float32),
            "recorded_noise": donors[noise_id],
        }
        sha = hashlib.sha256(speech.tobytes()).hexdigest()
        for btype, background in backgrounds.items():
            for leading in POSITIONS:
                v = make_variant(speech, background, leading)
                nid = noise_id if btype == "recorded_noise" else -1
                descriptions.append((row, btype, leading, nid, sha))
                variants.append(v)
    return descriptions, variants


# ---------------------------------------------------------------------------
# Example WAV export (fix #5: all 6 variants of the first clip per class)
# ---------------------------------------------------------------------------

def save_first_per_class_examples(
    selected: list[tuple],
    descriptions: list[tuple],
    variants: list[np.ndarray],
    output: Path,
) -> int:
    """Export all 6 variants (2 backgrounds x 3 positions) for the first clip of each class.

    Returns the number of files written (should be 12 for two classes).
    """
    first_per_class: dict[int, str] = {}
    for row, _speech, _idx in selected:
        label = int(row.label)
        if label not in first_per_class:
            first_per_class[label] = row.utt_id

    example_utt_ids = set(first_per_class.values())
    n_saved = 0
    for (row, btype, leading, _nid, _sha), variant in zip(descriptions, variants):
        if row.utt_id in example_utt_ids:
            fname = f"example_class{int(row.label)}_{btype}_lead{leading:.1f}.wav"
            sf.write(output / fname, variant, SAMPLE_RATE, subtype="FLOAT")
            n_saved += 1

    expected = 2 * len(POSITIONS) * len(first_per_class)   # backgrounds * positions * classes
    if n_saved != expected:
        print(
            f"[WARNING] Expected {expected} example WAVs, saved {n_saved}.",
            flush=True,
        )
    else:
        print(f"Saved {n_saved} example WAV files ({len(first_per_class)} clips x 6 variants).",
              flush=True)
    return n_saved


# ---------------------------------------------------------------------------
# Scoring: controlled-input CNN (fix #3: batched)
# ---------------------------------------------------------------------------

def score_cnn_batch(
    predictor,
    variants: list[np.ndarray],
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Score constructed waveforms in batches without re-trimming.

    Args:
        predictor: EchoVerifyPredictor or _FakePredictor.
        variants:  List of 4-second float32 arrays.
        batch_size: Maximum waveforms per GPU/CPU forward pass.

    Returns:
        (scores, logits) as float64 arrays of length len(variants).
    """
    all_scores: list[float] = []
    all_logits: list[float] = []
    for start in range(0, len(variants), batch_size):
        chunk = variants[start : start + batch_size]
        batch = torch.from_numpy(np.stack(chunk)).to(predictor.device)
        with torch.no_grad():
            logits_chunk = predictor.model(batch).flatten().cpu().numpy()
        scores_chunk = (1.0 / (1.0 + np.exp(-logits_chunk.astype(np.float64))))
        all_scores.extend(scores_chunk.tolist())
        all_logits.extend(logits_chunk.tolist())
    return np.array(all_scores, dtype=np.float64), np.array(all_logits, dtype=np.float64)


# ---------------------------------------------------------------------------
# Scoring: controlled-input fusion (fix #1: renamed, also batched)
# ---------------------------------------------------------------------------

def score_controlled_fusion_batch(
    raw_pred,
    trimmed_pred,
    policy: ReviewPolicy,
    variants: list[np.ndarray],
    batch_size: int = 64,
) -> tuple[np.ndarray, list[str]]:
    """Score controlled-input variants with the fusion policy in batches.

    Both CNNs receive the constructed waveform directly (bypass-trimmed),
    matching the controlled-input design of the per-model CNN columns.
    This is distinct from the deployed-app track.

    Returns:
        (fusion_scores, decisions)
    """
    all_raw_logits: list[float] = []
    all_trimmed_logits: list[float] = []
    for start in range(0, len(variants), batch_size):
        chunk = variants[start : start + batch_size]
        batch = torch.from_numpy(np.stack(chunk)).to(raw_pred.device)
        with torch.no_grad():
            raw_logits_chunk = raw_pred.model(batch).flatten().cpu().numpy()
            trimmed_logits_chunk = trimmed_pred.model(batch).flatten().cpu().numpy()
        all_raw_logits.extend(raw_logits_chunk.tolist())
        all_trimmed_logits.extend(trimmed_logits_chunk.tolist())
    fusion_scores = np.array([
        float(policy.score(rl, tl))
        for rl, tl in zip(all_raw_logits, all_trimmed_logits)
    ])
    decisions = [policy.decide(float(s)) for s in fusion_scores]
    return fusion_scores, decisions


# ---------------------------------------------------------------------------
# Scoring: deployed-app track (fix #2)
# ---------------------------------------------------------------------------

def score_app_sequential(
    reviewer: ReviewPredictor,
    variants: list[np.ndarray],
) -> list[dict]:
    """Score constructed variants through the full deployed-app pipeline.

    Each waveform is encoded to WAV bytes and passed to
    ReviewPredictor.predict(), which calls AudioPreprocessor internally.
    This matches exactly what the Streamlit app does for an uploaded file.

    Because AudioPreprocessor trims low-energy silence edges, any quiet
    background placed before or after the speech is typically removed before
    the CNNs see the audio.  This track therefore shows placement robustness
    under normal deployed conditions, in contrast to the controlled-input track
    which bypasses trimming.

    Returns:
        List of dicts with keys: score, decision, raw_score, trimmed_score,
        rejected, rejection_reason.
    """
    results: list[dict] = []
    for v in tqdm(variants, desc="App audit (deployed-app path)", leave=False):
        buf = io.BytesIO()
        sf.write(buf, v, SAMPLE_RATE, format="WAV", subtype="FLOAT")
        try:
            r = reviewer.predict(buf.getvalue())
            results.append({
                "fusion_score": float(r["score"]),
                "outcome": r["decision"],
                "raw_score": float(r["raw"]["raw_score"]),
                "trimmed_score": float(r["trimmed"]["raw_score"]),
                "rejected": False,
                "rejection_reason": "",
            })
        except (ValueError, RuntimeError) as exc:
            results.append({
                "fusion_score": float("nan"),
                "outcome": "REJECTED",
                "raw_score": float("nan"),
                "trimmed_score": float("nan"),
                "rejected": True,
                "rejection_reason": str(exc),
            })
    return results


# ---------------------------------------------------------------------------
# App consistency verification (fix #4)
# ---------------------------------------------------------------------------

def verify_app_consistency(
    reviewer: ReviewPredictor,
    variant: np.ndarray,
    recorded_fusion_score: float,
    recorded_outcome: str,
    label: str = "",
) -> None:
    """Assert that a direct ReviewPredictor.predict() call matches the recorded app result.

    Raises AssertionError if the score differs by more than 1e-6 or the
    outcome string differs.  Call this after the app audit to confirm that
    score_app_sequential() faithfully records what ReviewPredictor returns.
    """
    buf = io.BytesIO()
    sf.write(buf, variant, SAMPLE_RATE, format="WAV", subtype="FLOAT")
    direct = reviewer.predict(buf.getvalue())
    score_diff = abs(float(direct["score"]) - recorded_fusion_score)
    if score_diff > 1e-6:
        raise AssertionError(
            f"App audit consistency check failed{' (' + label + ')' if label else ''}: "
            f"recorded={recorded_fusion_score:.8f}, direct={direct['score']:.8f}, "
            f"diff={score_diff:.2e}"
        )
    if direct["decision"] != recorded_outcome:
        raise AssertionError(
            f"App audit consistency check failed{' (' + label + ')' if label else ''}: "
            f"recorded={recorded_outcome!r}, direct={direct['decision']!r}"
        )


# ---------------------------------------------------------------------------
# Smoke utilities
# ---------------------------------------------------------------------------

def build_smoke_reviewer(smoke_dir: Path) -> ReviewPredictor:
    """Save untrained CNN weights to files and return a ReviewPredictor.

    Used in smoke mode and tests that need a ReviewPredictor without real
    checkpoints.  The weights are randomly initialized and produce
    meaningless but numerically valid scores.
    """
    smoke_dir.mkdir(parents=True, exist_ok=True)
    policy_data = {
        "policy": {
            "raw_weight": 0.9,
            "trimmed_weight": 0.1,
            "intercept": 0.0,
            "binary_cutoff": 0.516,
            "lower_cutoff": 0.248,
            "upper_cutoff": 0.574,
        }
    }
    policy_path = smoke_dir / "smoke_review_policy.json"
    policy_path.write_text(json.dumps(policy_data), encoding="utf-8")

    for mode, threshold in (("raw", 0.807), ("trimmed", 0.291)):
        model = EchoVerifyCNN(
            sample_rate=SAMPLE_RATE, n_mels=64, n_fft=512, hop_length=160
        )
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "operating_threshold": threshold,
                "preprocessing_config": PreprocessConfig(mode=mode).to_dict(),
            },
            smoke_dir / f"smoke_{mode}.pt",
        )
    return ReviewPredictor(
        smoke_dir / "smoke_raw.pt",
        smoke_dir / "smoke_trimmed.pt",
        policy_path,
    )


def build_smoke_dataset(
    output: Path,
    seed: int = 42,
    per_class: int = 3,
    noise_donors: int = 2,
) -> tuple[list[tuple], list[np.ndarray]]:
    """Generate a minimal synthetic dataset for local smoke testing.

    Returns (selected, donors).
    """
    rng = np.random.default_rng(seed)
    target_rms = 10 ** (-50.0 / 20)

    donors: list[np.ndarray] = []
    donor_records: list[dict] = []
    for i in range(noise_donors):
        raw = rng.standard_normal(BACKGROUND_SAMPLES).astype(np.float32)
        rms = float(np.sqrt(np.mean(raw ** 2)))
        scaled = (raw * (target_rms / rms)).astype(np.float32)
        sf.write(output / f"noise_donor_{i}.wav", scaled, SAMPLE_RATE, subtype="FLOAT")
        donor_records.append({
            "noise_id": i, "utt_id": f"smoke_donor_{i}",
            "split": "synthetic", "side": "generated",
            "original_rms": rms, "target_dbfs": -50.0,
            "sha256": hashlib.sha256(scaled.tobytes()).hexdigest(),
        })
        donors.append(scaled)
    pd.DataFrame(donor_records).to_csv(output / "noise_donors.csv", index=False)

    class _FakeRow:
        def __init__(self, uid: int, label: int):
            suffix = "genuine" if label == 0 else "synthetic"
            self.utt_id = f"smoke_{suffix}_{uid:03d}"
            self.label = label
            self.attack_id = "-" if label == 0 else "A_smoke"
            self.speaker_id = f"SPK_{uid:03d}"

    selected: list[tuple] = []
    scanned: list[dict] = []
    for label in (0, 1):
        for i in range(per_class):
            if label == 0:
                t = np.arange(SPEECH_SAMPLES) / SAMPLE_RATE
                speech = (0.3 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
            else:
                speech = (rng.standard_normal(SPEECH_SAMPLES) * 0.3).astype(np.float32)
            row = _FakeRow(i, label)
            scanned.append({
                "utt_id": row.utt_id, "label": label,
                "attack_id": row.attack_id, "eligible": True,
                "retained_seconds": SPEECH_SAMPLES / SAMPLE_RATE,
            })
            selected.append((row, speech, i))
    pd.DataFrame(scanned).to_csv(output / "eligibility_screen.csv", index=False)
    print(
        f"Smoke dataset: {len(selected)} clips, {len(donors)} donors.",
        flush=True,
    )
    return selected, donors


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def _summarize_cnn(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Per-(model, background_type, leading_seconds, label) aggregates."""
    keys = ["model", "utt_id", "background_type"]
    ref = (
        scores_df[scores_df.leading_seconds == REFERENCE_POSITION]
        [keys + ["score", "prediction"]]
        .rename(columns={"score": "ref_score", "prediction": "ref_prediction"})
    )
    paired = scores_df.merge(ref, on=keys, validate="many_to_one")
    paired["score_change"] = paired.score - paired.ref_score
    paired["abs_change"] = paired.score_change.abs()
    paired["prediction_flipped"] = paired.prediction != paired.ref_prediction
    paired["incorrect"] = paired.prediction != paired.label
    summary = (
        paired
        .groupby(["model", "background_type", "leading_seconds", "label"])
        .agg(
            clips=("utt_id", "size"),
            mean_score=("score", "mean"),
            mean_signed_change=("score_change", "mean"),
            mean_abs_change=("abs_change", "mean"),
            max_abs_change=("abs_change", "max"),
            flip_rate=("prediction_flipped", "mean"),
            error_rate=("incorrect", "mean"),
        )
        .reset_index()
    )
    summary["error_interpretation"] = np.where(
        summary.label == 0,
        "genuine_false_positive_rate",
        "synthetic_false_negative_rate",
    )
    return summary


def _summarize_threeway(df: pd.DataFrame, binary_cutoff: float) -> pd.DataFrame:
    """Per-(background_type, leading_seconds, label) aggregates for three-way outcomes.

    Works for both the controlled-input fusion and the deployed-app track.
    Expects columns: utt_id, background_type, leading_seconds, label,
    fusion_score, outcome, rejected.
    """
    # Exclude rejected variants from all statistics
    valid = df[~df.rejected].copy()
    if valid.empty:
        return pd.DataFrame()

    keys = ["utt_id", "background_type"]
    ref = (
        valid[valid.leading_seconds == REFERENCE_POSITION]
        [keys + ["fusion_score", "outcome"]]
        .rename(columns={"fusion_score": "ref_score", "outcome": "ref_outcome"})
    )
    paired = valid.merge(ref, on=keys, validate="many_to_one")
    paired["score_change"] = paired.fusion_score - paired.ref_score
    paired["abs_change"] = paired.score_change.abs()
    # Three-way transition
    paired["outcome_changed"] = paired.outcome != paired.ref_outcome
    paired["binary_flipped"] = (
        (paired.fusion_score >= binary_cutoff) != (paired.ref_score >= binary_cutoff)
    )
    paired["flag_changed"] = (
        (paired.outcome == "Synthetic cues flagged")
        != (paired.ref_outcome == "Synthetic cues flagged")
    )
    # Decisive error: genuine flagged or synthetic given low score
    def _decisive_error(row):
        if row.label == 0:
            return row.outcome == "Synthetic cues flagged"
        return row.outcome == "Low synthetic score"
    paired["decisive_error"] = paired.apply(_decisive_error, axis=1)

    summary = (
        paired
        .groupby(["background_type", "leading_seconds", "label"])
        .agg(
            clips=("utt_id", "size"),
            mean_fusion_score=("fusion_score", "mean"),
            mean_signed_change=("score_change", "mean"),
            mean_abs_change=("abs_change", "mean"),
            max_abs_change=("abs_change", "max"),
            binary_flip_rate=("binary_flipped", "mean"),
            flag_change_rate=("flag_changed", "mean"),
            outcome_change_rate=("outcome_changed", "mean"),
            decisive_error_rate=("decisive_error", "mean"),
        )
        .reset_index()
    )
    summary["error_interpretation"] = np.where(
        summary.label == 0,
        "genuine_decisive_flag_rate",
        "synthetic_decisive_low_rate",
    )
    # Also count rejected variants per group for transparency
    rejected_counts = (
        df[df.rejected]
        .groupby(["background_type", "leading_seconds", "label"])
        .size()
        .reset_index(name="rejected_count")
    )
    summary = summary.merge(rejected_counts,
                            on=["background_type", "leading_seconds", "label"],
                            how="left")
    summary["rejected_count"] = summary["rejected_count"].fillna(0).astype(int)
    return summary


# ---------------------------------------------------------------------------
# Noise vs zeros helper (CNN only)
# ---------------------------------------------------------------------------

def _noise_vs_zeros(cnn_df: pd.DataFrame, output: Path) -> None:
    type_keys = ["model", "utt_id", "leading_seconds", "label"]
    zeros_df = cnn_df[cnn_df.background_type == "zeros"][
        type_keys + ["score", "prediction"]
    ]
    noise_df = cnn_df[cnn_df.background_type == "recorded_noise"][
        type_keys + ["score", "prediction"]
    ]
    pairs = noise_df.merge(
        zeros_df, on=type_keys, suffixes=("_noise", "_zeros"), validate="one_to_one"
    )
    pairs["noise_minus_zero_score"] = pairs.score_noise - pairs.score_zeros
    pairs["prediction_changed"] = pairs.prediction_noise != pairs.prediction_zeros
    pairs.to_csv(output / "noise_vs_zeros_scores.csv", index=False)
    (pairs
     .groupby(["model", "leading_seconds", "label"])
     .agg(
         clips=("utt_id", "size"),
         mean_noise_minus_zero=("noise_minus_zero_score", "mean"),
         prediction_change_rate=("prediction_changed", "mean"),
     )
     .reset_index()
     .to_csv(output / "noise_vs_zeros_summary.csv", index=False))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_cnn_summary(summary: pd.DataFrame, output: Path,
                       title_suffix: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for label, ax in enumerate(axes):
        part = summary[summary.label == label]
        for (model, btype), group in part.groupby(["model", "background_type"]):
            group = group.sort_values("leading_seconds")
            ax.plot(group.leading_seconds, 100 * group.flip_rate,
                    marker="o", label=f"{model} / {btype}")
        ax.set_title(
            ("Genuine" if label == 0 else "Synthetic")
            + f" speech{' (' + title_suffix + ')' if title_suffix else ''}"
        )
        ax.set_xlabel("Leading background (seconds)")
        ax.set_xticks(POSITIONS)
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Prediction flips vs. 0.5-s reference (%)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "cnn_flip_rates.png", dpi=160)
    plt.close(fig)


def _plot_threeway_summary(
    summary: pd.DataFrame,
    output: Path,
    filename: str,
    title_suffix: str = "",
) -> None:
    if summary.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for label, ax in enumerate(axes):
        part = summary[summary.label == label]
        for btype, group in part.groupby("background_type"):
            group = group.sort_values("leading_seconds")
            ax.plot(group.leading_seconds, 100 * group.outcome_change_rate,
                    marker="s", label=f"{btype} (outcome)")
            ax.plot(group.leading_seconds, 100 * group.binary_flip_rate,
                    marker="o", linestyle="--", label=f"{btype} (binary cutoff)")
        ax.set_title(
            ("Genuine" if label == 0 else "Synthetic")
            + f" speech{' (' + title_suffix + ')' if title_suffix else ''}"
        )
        ax.set_xlabel("Leading background (seconds)")
        ax.set_xticks(POSITIONS)
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Change rate vs. 0.5-s reference (%)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main audit logic
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:  # noqa: C901
    if not args.smoke_test:
        for attr, label in [
            ("subset_raw_ckpt", "subset raw checkpoint"),
            ("full_raw_ckpt", "full-training raw checkpoint"),
            ("full_trimmed_ckpt", "full-training trimmed checkpoint"),
            ("full_policy", "full-training fusion policy"),
        ]:
            p = Path(getattr(args, attr))
            if not p.exists():
                raise FileNotFoundError(
                    f"Required {label} not found: {p}\n"
                    "Pass --smoke-test to run without real checkpoints."
                )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    is_smoke = bool(args.smoke_test)
    device = None if args.device == "auto" else args.device
    batch_size = int(args.batch_size)

    # --- load CNN predictors ---
    class _FakePredictor:
        """Thin stand-in for EchoVerifyPredictor (smoke mode only)."""
        def __init__(self, threshold: float, mode: str):
            self.operating_threshold = threshold
            self.device = torch.device("cpu")
            self.model = EchoVerifyCNN(
                sample_rate=SAMPLE_RATE, n_mels=64, n_fft=512, hop_length=160,
            ).eval()
            self.prep_config = PreprocessConfig(mode=mode)

    if is_smoke:
        print("Smoke mode: using untrained CNN weights.", flush=True)
        predictors = {
            "subset-raw": _FakePredictor(0.437, "raw"),
            "full-raw": _FakePredictor(0.807, "raw"),
            "full-trimmed": _FakePredictor(0.291, "trimmed"),
        }
        policy = ReviewPolicy(
            raw_weight=0.9, trimmed_weight=0.1, intercept=0.0,
            binary_cutoff=0.516, lower_cutoff=0.248, upper_cutoff=0.574,
        )
    else:
        print("Loading checkpoints...", flush=True)
        predictors = {}
        for name, ckpt_attr in [
            ("subset-raw", "subset_raw_ckpt"),
            ("full-raw", "full_raw_ckpt"),
            ("full-trimmed", "full_trimmed_ckpt"),
        ]:
            predictors[name] = EchoVerifyPredictor(
                Path(getattr(args, ckpt_attr)), device=device
            )
            cfg = predictors[name].prep_config
            if cfg.sample_rate != SAMPLE_RATE or cfg.target_samples != TOTAL_SAMPLES:
                raise ValueError(
                    f"Checkpoint {name} requires 16 kHz / 4-second config; "
                    f"got {cfg.sample_rate} Hz / {cfg.target_samples} samples."
                )
        policy = ReviewPolicy.load(Path(args.full_policy))
        print("Checkpoints loaded.", flush=True)

    thresholds = {k: v.operating_threshold for k, v in predictors.items()}

    # --- build ReviewPredictor for app track ---
    _smoke_tmp = None
    try:
        if is_smoke:
            _smoke_tmp = tempfile.mkdtemp(prefix="echoverify_smoke_ckpt_")
            reviewer = build_smoke_reviewer(Path(_smoke_tmp))
        else:
            reviewer = ReviewPredictor(
                Path(args.full_raw_ckpt),
                Path(args.full_trimmed_ckpt),
                Path(args.full_policy),
                device=device,
            )

        # --- build dataset ---
        if is_smoke:
            print("Building synthetic smoke-test dataset...", flush=True)
            selected, donors = build_smoke_dataset(
                output, seed=args.seed,
                per_class=args.per_class,
                noise_donors=args.noise_donors,
            )
        else:
            print("Loading ASVspoof protocol...", flush=True)
            loader = AudioPreprocessor()
            protocol = ASVSpoofProtocol(args.data_root)
            donors = collect_noise(
                protocol.load_split("train"), loader, output,
                args.seed, args.trim_top_db, args.noise_dbfs, args.noise_donors,
            )
            selected = select_speech(
                protocol.load_split("eval"), loader,
                args.per_class, args.seed, args.trim_top_db, output,
            )

        # --- build all variants ---
        descriptions, variants = build_all_variants(selected, donors)
        print(f"Built {len(variants)} variant waveforms.", flush=True)

        # --- example WAV export (fix #5) ---
        save_first_per_class_examples(selected, descriptions, variants, output)

        # === CONTROLLED-INPUT TRACK ===

        # Score CNN models
        cnn_records: list[dict] = []
        for name, predictor in tqdm(predictors.items(), desc="Controlled CNN scoring"):
            scores, logits = score_cnn_batch(predictor, variants, batch_size=batch_size)
            threshold = predictor.operating_threshold
            for (row, btype, leading, nid, sha), score, logit in zip(
                descriptions, scores, logits
            ):
                cnn_records.append({
                    "model": name,
                    "utt_id": row.utt_id,
                    "label": int(row.label),
                    "attack_id": row.attack_id,
                    "speaker_id": row.speaker_id,
                    "background_type": btype,
                    "noise_id": nid,
                    "leading_seconds": leading,
                    "trailing_seconds": round(1.0 - leading, 1),
                    "score": float(score),
                    "logit": float(logit),
                    "threshold": float(threshold),
                    "prediction": int(score >= threshold),
                    "speech_sha256": sha,
                })

        # Score controlled-input fusion
        ctrl_fusion_scores, ctrl_decisions = score_controlled_fusion_batch(
            predictors["full-raw"],
            predictors["full-trimmed"],
            policy,
            variants,
            batch_size=batch_size,
        )
        ctrl_fusion_records: list[dict] = []
        for (row, btype, leading, nid, sha), fscore, decision in zip(
            descriptions, ctrl_fusion_scores, ctrl_decisions
        ):
            ctrl_fusion_records.append({
                "utt_id": row.utt_id,
                "label": int(row.label),
                "attack_id": row.attack_id,
                "speaker_id": row.speaker_id,
                "background_type": btype,
                "noise_id": nid,
                "leading_seconds": leading,
                "trailing_seconds": round(1.0 - leading, 1),
                "fusion_score": float(fscore),
                "outcome": decision,
                "outcome_int": OUTCOME_ORDER[decision],
                "rejected": False,
                "rejection_reason": "",
                "speech_sha256": sha,
            })

        # === DEPLOYED-APP TRACK ===
        print("Running deployed-app track...", flush=True)
        app_results = score_app_sequential(reviewer, variants)
        app_records: list[dict] = []
        for (row, btype, leading, nid, sha), app_r in zip(descriptions, app_results):
            app_records.append({
                "utt_id": row.utt_id,
                "label": int(row.label),
                "attack_id": row.attack_id,
                "speaker_id": row.speaker_id,
                "background_type": btype,
                "noise_id": nid,
                "leading_seconds": leading,
                "trailing_seconds": round(1.0 - leading, 1),
                "fusion_score": app_r["fusion_score"],
                "outcome": app_r["outcome"],
                "outcome_int": OUTCOME_ORDER.get(app_r["outcome"], -1),
                "raw_score": app_r["raw_score"],
                "trimmed_score": app_r["trimmed_score"],
                "rejected": app_r["rejected"],
                "rejection_reason": app_r["rejection_reason"],
                "speech_sha256": sha,
            })

        # === APP CONSISTENCY VERIFICATION (fix #4) ===
        # Find the first non-rejected app record and verify it matches a direct call.
        verified = False
        for idx, (app_rec, (row, btype, leading, nid, sha)) in enumerate(
            zip(app_records, descriptions)
        ):
            if app_rec["rejected"] or np.isnan(app_rec["fusion_score"]):
                continue
            try:
                verify_app_consistency(
                    reviewer,
                    variants[idx],
                    app_rec["fusion_score"],
                    app_rec["outcome"],
                    label=f"clip {app_rec['utt_id']}, {btype}, lead={leading}",
                )
                print(
                    f"App consistency verified: clip={app_rec['utt_id']}, "
                    f"score={app_rec['fusion_score']:.6f}, "
                    f"outcome={app_rec['outcome']!r}  [OK]",
                    flush=True,
                )
                verified = True
            except AssertionError as exc:
                print(f"[WARNING] {exc}", flush=True)
            break
        if not verified:
            print("[WARNING] App consistency check skipped (all variants rejected).",
                  flush=True)

        # --- save raw score files ---
        cnn_df = pd.DataFrame(cnn_records)
        ctrl_fusion_df = pd.DataFrame(ctrl_fusion_records)
        app_df = pd.DataFrame(app_records)
        cnn_df.to_csv(output / "cnn_scores.csv", index=False)
        ctrl_fusion_df.to_csv(output / "controlled_fusion_scores.csv", index=False)
        app_df.to_csv(output / "app_scores.csv", index=False)

        # --- summaries ---
        cnn_summary = _summarize_cnn(cnn_df)
        ctrl_fusion_summary = _summarize_threeway(ctrl_fusion_df, policy.binary_cutoff)
        app_summary = _summarize_threeway(app_df, policy.binary_cutoff)
        cnn_summary.to_csv(output / "cnn_summary.csv", index=False)
        ctrl_fusion_summary.to_csv(output / "controlled_fusion_summary.csv", index=False)
        app_summary.to_csv(output / "app_summary.csv", index=False)

        # --- noise vs zeros ---
        _noise_vs_zeros(cnn_df, output)

        # --- plots ---
        suffix = "smoke test" if is_smoke else f"{args.per_class}/class"
        _plot_cnn_summary(cnn_summary, output, title_suffix=suffix)
        _plot_threeway_summary(
            ctrl_fusion_summary, output,
            "controlled_fusion_outcome_change_rates.png",
            title_suffix=f"controlled-input fusion, {suffix}",
        )
        _plot_threeway_summary(
            app_summary, output,
            "app_outcome_change_rates.png",
            title_suffix=f"deployed-app, {suffix}",
        )

        # --- metadata ---
        rejected_total = int(app_df["rejected"].sum())
        metadata: dict = {
            "is_smoke_test": is_smoke,
            "settings": {
                k: v for k, v in vars(args).items()
                if not k.endswith("ckpt") and k != "full_policy"
            },
            "checkpoints": {
                "subset_raw": str(args.subset_raw_ckpt) if not is_smoke else "smoke",
                "full_raw": str(args.full_raw_ckpt) if not is_smoke else "smoke",
                "full_trimmed": str(args.full_trimmed_ckpt) if not is_smoke else "smoke",
                "full_policy": str(args.full_policy) if not is_smoke else "smoke",
            },
            "evaluation_clips": len(selected),
            "evaluation_class_counts": {
                "genuine": args.per_class,
                "synthetic": args.per_class,
            },
            "cnn_thresholds": thresholds,
            "fusion_policy": {
                "raw_weight": policy.raw_weight,
                "trimmed_weight": policy.trimmed_weight,
                "intercept": policy.intercept,
                "lower_cutoff": policy.lower_cutoff,
                "upper_cutoff": policy.upper_cutoff,
            },
            "positions": list(POSITIONS),
            "reference_position": REFERENCE_POSITION,
            "batch_size": batch_size,
            "app_track_rejected": rejected_total,
            "output_files": {
                "controlled_cnn": ["cnn_scores.csv", "cnn_summary.csv"],
                "controlled_fusion": [
                    "controlled_fusion_scores.csv",
                    "controlled_fusion_summary.csv",
                    "controlled_fusion_outcome_change_rates.png",
                ],
                "deployed_app": [
                    "app_scores.csv", "app_summary.csv",
                    "app_outcome_change_rates.png",
                ],
                "shared": [
                    "noise_vs_zeros_scores.csv", "noise_vs_zeros_summary.csv",
                    "eligibility_screen.csv", "noise_donors.csv",
                    "cnn_flip_rates.png", "audit_config.json",
                ],
            },
            "note": (
                "CONTROLLED-INPUT TRACK: constructed variants bypass AudioPreprocessor "
                "trimming. Placement is the only variable. "
                "DEPLOYED-APP TRACK: each variant is passed as WAV bytes to "
                "ReviewPredictor.predict(), which runs the full AudioPreprocessor "
                "pipeline (raw and trimmed views, crop, and pad). "
                "Binary flips compare predictions at the saved binary cutoff. "
                "Flag changes track transitions into or out of Synthetic cues flagged. "
                "Outcome changes track transitions between any review outcomes. "
                "Each rate compares paired clips against the 0.5-s reference."
            ),
        }
        (output / "audit_config.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        # --- console summary ---
        print("\n=== CNN flip rates (% vs. 0.5-s reference) ===", flush=True)
        print(
            cnn_summary[
                ["model", "background_type", "leading_seconds", "label",
                 "clips", "flip_rate", "error_rate"]
            ].to_string(index=False),
            flush=True,
        )
        print("\n=== Controlled-input fusion outcome changes ===", flush=True)
        if not ctrl_fusion_summary.empty:
            print(
                ctrl_fusion_summary[
                    ["background_type", "leading_seconds", "label", "clips",
                     "binary_flip_rate", "outcome_change_rate"]
                ].to_string(index=False),
                flush=True,
            )
        print("\n=== Deployed-app outcome changes ===", flush=True)
        if not app_summary.empty:
            print(
                app_summary[
                    ["background_type", "leading_seconds", "label", "clips",
                     "binary_flip_rate", "outcome_change_rate", "rejected_count"]
                ].to_string(index=False),
                flush=True,
            )
        if rejected_total > 0:
            print(
                f"\n[NOTE] {rejected_total} variants rejected by AudioPreprocessor "
                f"in the deployed-app track (see app_scores.csv rejection_reason).",
                flush=True,
            )
        if is_smoke:
            print(f"\n[SMOKE TEST] Results saved to {output}", flush=True)
            print("Scores from untrained weights only. Label these as a smoke test.",
                  flush=True)
        else:
            print(
                f"\nSaved {len(cnn_records)} CNN scores, "
                f"{len(ctrl_fusion_records)} controlled-fusion scores, and "
                f"{len(app_records)} app scores to {output}.",
                flush=True,
            )

    finally:
        if _smoke_tmp and Path(_smoke_tmp).exists():
            shutil.rmtree(_smoke_tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data-root", default="",
                   help="ASVspoof 2019 LA root (required unless --smoke-test).")
    p.add_argument("--subset-raw-ckpt",
                   default="checkpoints/raw/best_model.pt")
    p.add_argument("--full-raw-ckpt",
                   default="checkpoints/full_training/raw/best_model.pt")
    p.add_argument("--full-trimmed-ckpt",
                   default="checkpoints/full_training/trimmed/best_model.pt")
    p.add_argument("--full-policy",
                   default="results/full_training/fusion/review_policy.json")
    p.add_argument("--output-dir", default="results/placement_audit")
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--noise-donors", type=int, default=5)
    p.add_argument("--noise-dbfs", type=float, default=-50.0)
    p.add_argument("--trim-top-db", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64,
                   help="Waveforms per forward pass for the CNN and controlled-fusion tracks.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--smoke-test", action="store_true",
                   help="Run with synthetic data and untrained weights. "
                        "No dataset or real checkpoints required.")
    return p


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()
    if not args.smoke_test and args.noise_dbfs > -30:
        parser.error("--noise-dbfs must be -30 or lower.")
    run(args)
