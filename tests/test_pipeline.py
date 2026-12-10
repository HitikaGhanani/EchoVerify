"""Unit, integration, and regression test suite for EchoVerify.

All terminal output uses ASCII characters only for Windows console compatibility.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

# Add project root to sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.data.dataset import create_stratified_manifest, get_manifest_statistics
from src.data.preprocessing import AudioPreprocessor, PreprocessConfig, compute_silence_boundaries
from src.data.protocol import ASVSpoofProtocol, get_repo_root, resolve_dataset_root
from src.evaluation.metrics import compute_all_metrics, compute_eer, find_operating_threshold
from src.evaluation.visualizer import plot_confusion_matrix, plot_training_curves
from src.models.cnn import EchoVerifyCNN, SpectrogramExtractor
from src.models.silence_baseline import extract_silence_features
from src.predict import EchoVerifyPredictor


def create_synthetic_wav(
    duration_sec: float = 2.5,
    sample_rate: int = 16000,
    lead_silence_sec: float = 0.5,
    trail_silence_sec: float = 0.5,
) -> np.ndarray:
    """Generate a synthetic sine wave surrounded by silence."""
    total_samples = int(duration_sec * sample_rate)
    lead_samples = int(lead_silence_sec * sample_rate)
    trail_samples = int(trail_silence_sec * sample_rate)
    active_samples = max(0, total_samples - lead_samples - trail_samples)

    t = np.arange(active_samples) / sample_rate
    sine = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    audio = np.zeros(total_samples, dtype=np.float32)
    audio[lead_samples : lead_samples + active_samples] = sine
    return audio


def test_regression_spectrogram_batch_independence():
    """Regression Check 1: Features of a clip must agree whether processed alone or batched."""
    print("[TEST] Running Regression 1: Spectrogram batch composition independence...")
    extractor = SpectrogramExtractor(sample_rate=16000, n_mels=64, n_fft=512, hop_length=160)
    extractor.eval()

    # Generate quiet clip (amplitude 1e-4) and very loud clip (amplitude 10.0, ~100 dB difference)
    quiet_clip = torch.randn(1, 64000) * 0.0001
    loud_clip = torch.randn(1, 64000) * 10.0

    with torch.no_grad():
        spec_alone = extractor(quiet_clip)
        batch = torch.cat([quiet_clip, loud_clip], dim=0)
        spec_batched = extractor(batch)

    spec_quiet_from_batch = spec_batched[0:1]
    max_diff = float((spec_alone - spec_quiet_from_batch).abs().max().item())

    assert max_diff < 1e-4, (
        f"Spectrogram extraction is batch-dependent! Max difference = {max_diff:.4f} dB"
    )
    assert spec_alone.shape == (1, 1, 64, 401), f"Unexpected shape: {spec_alone.shape}"
    print(f"  [PASSED] Spectrogram batch independence verified (max diff: {max_diff:.6e} dB).")


def test_regression_silence_boundaries():
    """Regression Check 2: Ending boundary coverage, continuous signals, all-zero audio, quiet speech."""
    print("[TEST] Running Regression 2: Silence boundary and frame coverage...")

    # Case A: Continuous 16 kHz audio (64,000 samples) must lose ZERO samples
    continuous = np.sin(np.linspace(0, 500, 64000)).astype(np.float32)
    start_c, end_c, meta_c = compute_silence_boundaries(continuous, sample_rate=16000)
    assert start_c == 0, f"Continuous audio start was {start_c}, expected 0"
    assert end_c == 64000, f"Continuous audio lost {64000 - end_c} samples at end!"
    assert meta_c["active_sec"] == 4.0
    assert meta_c["lead_silence_sec"] == 0.0
    assert meta_c["trail_silence_sec"] == 0.0
    dur_sum = meta_c["lead_silence_sec"] + meta_c["active_sec"] + meta_c["trail_silence_sec"]
    assert abs(dur_sum - meta_c["total_sec"]) < 1e-6, "Durations must partition total duration"

    # Case B: All-zero audio must NOT be reported as active speech
    all_zeros = np.zeros(32000, dtype=np.float32)
    start_z, end_z, meta_z = compute_silence_boundaries(all_zeros, sample_rate=16000)
    assert meta_z["active_sec"] == 0.0, "All-zero audio was erroneously reported as active speech!"
    assert meta_z["edge_silence_sec"] == 2.0
    dur_sum_z = meta_z["lead_silence_sec"] + meta_z["active_sec"] + meta_z["trail_silence_sec"]
    assert abs(dur_sum_z - meta_z["total_sec"]) < 1e-6

    # Verify preprocessor rejects all-zero audio with ValueError
    prep = AudioPreprocessor(PreprocessConfig())
    rejected = False
    try:
        prep.process_waveform(all_zeros)
    except ValueError as ve:
        rejected = True
        assert "all zeros" in str(ve).lower() or "silent" in str(ve).lower()
    assert rejected, "AudioPreprocessor did not reject all-zero audio!"

    # Case C: Short clips (fewer samples than frame_length 512)
    short_audio = 0.5 * np.sin(np.linspace(0, 10, 200)).astype(np.float32)
    start_s, end_s, meta_s = compute_silence_boundaries(short_audio, sample_rate=16000)
    assert meta_s["active_sec"] > 0.0, "Short active clip had 0 active speech!"
    assert abs(meta_s["lead_silence_sec"] + meta_s["active_sec"] + meta_s["trail_silence_sec"] - meta_s["total_sec"]) < 1e-6

    # Case D: Known leading and trailing silence
    known = create_synthetic_wav(duration_sec=3.0, sample_rate=16000, lead_silence_sec=0.5, trail_silence_sec=0.7)
    start_k, end_k, meta_k = compute_silence_boundaries(known, sample_rate=16000, top_db=30.0)
    assert abs(meta_k["lead_silence_sec"] - 0.5) < 0.06, f"Lead mismatch: {meta_k['lead_silence_sec']}"
    assert abs(meta_k["trail_silence_sec"] - 0.7) < 0.06, f"Trail mismatch: {meta_k['trail_silence_sec']}"

    # Case E: Quiet speech must NOT be accidentally removed
    quiet_speech = 0.005 * np.sin(np.linspace(0, 200, 32000)).astype(np.float32)
    _, _, meta_q = compute_silence_boundaries(quiet_speech, sample_rate=16000, top_db=30.0)
    assert meta_q["active_sec"] > 1.8, "Quiet speech was accidentally trimmed!"

    print("  [PASSED] Silence boundary and duration coverage checks passed.")


def test_regression_threshold_and_precision():
    """Regression Check 3: Full precision preservation, constant scores, and single-class inputs."""
    print("[TEST] Running Regression 3: Threshold precision and edge-case handling...")

    # Case A: Close score preservation ([0.60001, 0.60004])
    y_true = np.array([0, 1])
    y_scores = np.array([0.60001, 0.60004])
    metrics = compute_all_metrics(y_true, y_scores)

    op_thresh = metrics["operating_threshold"]
    # Check threshold is unrounded full precision
    assert abs(op_thresh - 0.60004) < 1e-7, f"Threshold was truncated: {op_thresh}"

    # Recomputed predictions using saved threshold must match reported metrics
    recomputed_pred = (y_scores >= op_thresh).astype(int)
    assert (recomputed_pred == y_true).all(), (
        f"Recomputed predictions {recomputed_pred} do not match labels {y_true}"
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["genuine_speech_fpr"] == 0.0
    assert metrics["spoof_fnr"] == 0.0

    # Case B: Constant scores
    y_true_const = np.array([0, 1])
    y_scores_const = np.array([0.5, 0.5])
    metrics_const = compute_all_metrics(y_true_const, y_scores_const)

    assert not np.isinf(metrics_const["operating_threshold"]), "Operating threshold was inf!"
    assert not np.isnan(metrics_const["operating_threshold"]), "Operating threshold was nan!"
    # Ensure serializable to standard JSON
    json_str = json.dumps(metrics_const)
    assert "Infinity" not in json_str and "NaN" not in json_str

    # Case C: Single-class inputs (all bonafide, all spoof)
    y_all_bonafide = np.array([0, 0, 0, 0])
    y_scores_b = np.array([0.1, 0.2, 0.3, 0.4])
    metrics_bona = compute_all_metrics(y_all_bonafide, y_scores_b)

    assert metrics_bona["genuine_speech_fpr"] is not None
    assert metrics_bona["spoof_fnr"] is None, "Spoof FNR must be None when spoof class is absent!"
    assert metrics_bona["precision"] is None
    assert metrics_bona["recall"] is None
    assert metrics_bona["f1"] is None
    assert metrics_bona["roc_auc"] is None
    assert metrics_bona["eer"] is None

    y_all_spoof = np.array([1, 1, 1, 1])
    y_scores_s = np.array([0.7, 0.8, 0.85, 0.9])
    metrics_spoof = compute_all_metrics(y_all_spoof, y_scores_s)
    assert metrics_spoof["genuine_speech_fpr"] is None, "Genuine FPR must be None when bonafide class is absent!"
    assert metrics_spoof["spoof_fnr"] is not None
    assert metrics_spoof["roc_auc"] is None
    assert metrics_spoof["eer"] is None

    # JSON round-trip check
    json_bona = json.dumps(metrics_bona)
    assert '"spoof_fnr": null' in json_bona
    assert '"roc_auc": null' in json_bona

    print("  [PASSED] Threshold precision and edge-case metric checks passed.")


def test_regression_silence_baseline_and_alignment():
    """Regression Check 4: Silence baseline uses strictly lead/trail features and preserves alignment."""
    print("[TEST] Running Regression 4: Silence-only baseline feature contract and alignment...")

    temp_dir = Path(tempfile.mkdtemp())
    try:
        # Create mock audio files and dataframe
        rows = []
        for i in range(10):
            audio = create_synthetic_wav(duration_sec=2.0, lead_silence_sec=0.2 + i * 0.05, trail_silence_sec=0.3)
            audio_path = temp_dir / f"clip_{i}.wav"
            sf.write(str(audio_path), audio, 16000)
            rows.append({
                "utt_id": f"utt_{i}",
                "attack_id": "A01" if i >= 5 else "-",
                "label": 1 if i >= 5 else 0,
                "audio_path": audio_path,
            })

        # Add one intentionally unreadable file
        unreadable_path = temp_dir / "corrupted.wav"
        with open(unreadable_path, "wb") as f:
            f.write(b"not an audio file")
        rows.append({
            "utt_id": "utt_corrupt",
            "attack_id": "A02",
            "label": 1,
            "audio_path": unreadable_path,
        })

        df = pd.DataFrame(rows)
        prep = AudioPreprocessor(PreprocessConfig(mode="raw"))
        X, y, utts, attacks, unreadable = extract_silence_features(df, prep)

        # Feature matrix must have exactly 2 columns: lead_silence_sec and trail_silence_sec
        assert X.shape == (10, 2), f"Expected shape (10, 2), got {X.shape}"
        assert len(y) == 10
        assert len(utts) == 10
        assert len(attacks) == 10
        assert len(unreadable) == 1, f"Expected 1 unreadable file, got {len(unreadable)}"
        assert unreadable[0][0] == "utt_corrupt"

        # Verify alignment: utt_i matches clip_i
        for idx, u in enumerate(utts):
            assert u == f"utt_{idx}"

        print("  [PASSED] Silence baseline feature contract and alignment verified.")
    finally:
        shutil.rmtree(temp_dir)


def test_regression_dataset_path_resolution():
    """Regression Check 5: Repository root points to repo root; invalid path raises clear error."""
    print("[TEST] Running Regression 5: Dataset path resolution and error handling...")

    # Check repository root resolution
    root = get_repo_root()
    assert (root / "src").is_dir(), f"Resolved repo root {root} is missing src/!"
    assert (root / "requirements.txt").is_file(), f"Resolved repo root {root} is missing requirements.txt!"
    assert root.resolve() == Path(__file__).resolve().parents[1], f"Incorrect repo root: {root}"

    # Explicit invalid dataset path must raise FileNotFoundError immediately
    invalid_path = Path("C:/non_existent_dataset_path_123456789")
    raised = False
    try:
        resolve_dataset_root(data_root=invalid_path)
    except FileNotFoundError as e:
        raised = True
        assert "Explicitly supplied dataset path does not exist" in str(e)
    assert raised, "Explicitly invalid data-root did not raise FileNotFoundError!"

    # Explicit existing path missing protocols must raise clear FileNotFoundError
    raised_missing = False
    try:
        resolve_dataset_root(data_root=root / "docs")
    except FileNotFoundError as e:
        raised_missing = True
        assert "Explicitly supplied dataset path is invalid" in str(e)
    assert raised_missing, "Explicit invalid directory did not raise protocol error!"

    print("  [PASSED] Dataset path resolution checks passed.")


def test_stratified_manifest():
    print("[TEST] Testing create_stratified_manifest...")
    data = []
    for i in range(20):
        data.append({"speaker_id": "LA_0001", "utt_id": f"bona_{i}", "unused": "-", "attack_id": "-", "label": 0, "audio_path": Path(f"bona_{i}.flac")})
    for i in range(80):
        attack = f"A{1 + (i % 6):02d}"
        data.append({"speaker_id": "LA_0002", "utt_id": f"spoof_{i}", "unused": "-", "attack_id": attack, "label": 1, "audio_path": Path(f"spoof_{i}.flac")})

    df = pd.DataFrame(data)
    sampled = create_stratified_manifest(df, max_samples=30, seed=42)

    assert len(sampled) == 30
    assert (sampled["label"] == 0).sum() > 0
    assert (sampled["label"] == 1).sum() > 0

    attacks_in_sampled = set(sampled["attack_id"].unique())
    expected_attacks = {"-", "A01", "A02", "A03", "A04", "A05", "A06"}
    assert attacks_in_sampled == expected_attacks, f"Missing attacks: {expected_attacks - attacks_in_sampled}"

    stats = get_manifest_statistics(sampled)
    assert stats["total_clips"] == 30
    print("  [PASSED] Stratified manifest tests passed.")


def test_cnn_architecture():
    print("[TEST] Testing EchoVerifyCNN forward pass and shapes...")
    model = EchoVerifyCNN(sample_rate=16000, n_mels=64, n_fft=512, hop_length=160)
    batch_waveform = torch.randn(4, 64000)

    logits = model(batch_waveform)
    assert logits.shape == (4, 1), f"Expected shape (4, 1), got {logits.shape}"

    scores = model.predict_proba(batch_waveform)
    assert scores.shape == (4, 1)
    assert (scores >= 0.0).all() and (scores <= 1.0).all()

    spec = model.spectrogram_extractor(batch_waveform)
    assert spec.shape[1] == 1
    assert spec.shape[2] == 64
    assert spec.shape[3] == 401
    print("  [PASSED] CNN architecture tests passed.")


def test_end_to_end_inference():
    print("[TEST] Testing end-to-end checkpoint saving and EchoVerifyPredictor inference...")
    temp_dir = Path(tempfile.mkdtemp())
    try:
        model = EchoVerifyCNN()
        prep_config = PreprocessConfig(mode="raw", sample_rate=16000)

        ckpt_path = temp_dir / "best_model.pt"
        torch.save(
            {
                "epoch": 1,
                "model_state_dict": model.state_dict(),
                "operating_threshold": 0.42000000001,
                "eer_threshold": 0.42000000001,
                "preprocessing_config": prep_config.to_dict(),
                "seed": 42,
                "dev_metrics": {"eer": 0.05, "roc_auc": 0.98, "genuine_speech_fpr": 0.03},
            },
            ckpt_path,
        )

        audio = create_synthetic_wav(duration_sec=2.0)
        audio_file = temp_dir / "sample.wav"
        sf.write(str(audio_file), audio, 16000)

        predictor = EchoVerifyPredictor(checkpoint_path=ckpt_path)
        result = predictor.predict(audio_file)

        assert "prediction" in result
        assert abs(result["operating_threshold"] - 0.42) < 0.01
        assert "processed_waveform" in result
        assert len(result["processed_waveform"]) == 64000
        assert "log_mel_spectrogram" in result
        assert result["log_mel_spectrogram"].shape[0] == 64

        buffer = io.BytesIO()
        sf.write(buffer, audio, 16000, format="WAV")
        buffer.seek(0)
        result_buf = predictor.predict(buffer.getvalue())
        assert result_buf["prediction"] in ["Genuine", "Synthetic"]

        cm_fig_path = temp_dir / "cm.png"
        plot_confusion_matrix({"tn": 10, "fp": 1, "fn": 2, "tp": 20}, out_path=cm_fig_path)
        assert cm_fig_path.exists()

        history = {"epoch": [1, 2], "train_loss": [0.5, 0.3], "dev_loss": [0.6, 0.4], "dev_roc_auc": [0.9, 0.95], "dev_eer": [0.1, 0.05]}
        curves_path = temp_dir / "curves.png"
        plot_training_curves(history, out_path=curves_path)
        assert curves_path.exists()

        print("  [PASSED] End-to-end inference tests passed.")
    finally:
        shutil.rmtree(temp_dir)


def test_placement_audit_smoke():
    """Smoke test: placement_audit produces both tracks and all required output files."""
    print("[TEST] Running placement audit smoke test (both tracks)...")
    import shutil
    import tempfile
    from src.placement_audit import run as audit_run, _build_parser

    temp_dir = Path(tempfile.mkdtemp())
    try:
        parser = _build_parser()
        args = parser.parse_args([
            "--smoke-test",
            "--output-dir", str(temp_dir),
            "--per-class", "2",
            "--noise-donors", "2",
            "--seed", "7",
            "--batch-size", "4",   # small batch to exercise batching logic
        ])
        audit_run(args)

        # --- Required output files (fix #1 and #2: controlled + app tracks) ---
        required = [
            # controlled-input CNN
            "cnn_scores.csv",
            "cnn_summary.csv",
            "cnn_flip_rates.png",
            # controlled-input fusion (fix #1: renamed)
            "controlled_fusion_scores.csv",
            "controlled_fusion_summary.csv",
            "controlled_fusion_outcome_change_rates.png",
            # deployed-app track (fix #2: new)
            "app_scores.csv",
            "app_summary.csv",
            "app_outcome_change_rates.png",
            # shared
            "noise_vs_zeros_scores.csv",
            "noise_vs_zeros_summary.csv",
            "eligibility_screen.csv",
            "noise_donors.csv",
            "audit_config.json",
        ]
        for fname in required:
            assert (temp_dir / fname).exists(), f"Missing expected output: {fname}"

        # --- CNN scores ---
        cnn = pd.read_csv(temp_dir / "cnn_scores.csv")
        expected_models = {"subset-raw", "full-raw", "full-trimmed"}
        assert set(cnn.model.unique()) == expected_models, (
            f"Models in cnn_scores: {set(cnn.model.unique())}"
        )
        # 3 models x 2 clips/class x 2 classes x 2 backgrounds x 3 positions = 72
        expected_cnn_rows = 3 * 2 * 2 * 2 * 3
        assert len(cnn) == expected_cnn_rows, (
            f"Expected {expected_cnn_rows} cnn_scores rows, got {len(cnn)}"
        )
        for col in ("model", "utt_id", "label", "background_type",
                    "leading_seconds", "score", "logit", "threshold", "prediction"):
            assert col in cnn.columns, f"Missing CNN column: {col}"
        assert set(cnn.background_type.unique()) == {"zeros", "recorded_noise"}
        assert set(cnn.leading_seconds.unique()) == {0.1, 0.5, 0.9}
        assert cnn.score.between(0.0, 1.0).all(), "CNN scores must be in [0, 1]"
        assert cnn.prediction.isin([0, 1]).all(), "Predictions must be 0 or 1"

        # --- Controlled-input fusion scores (fix #1: renamed from fusion_scores.csv) ---
        ctrl = pd.read_csv(temp_dir / "controlled_fusion_scores.csv")
        expected_ctrl_rows = 2 * 2 * 2 * 3   # clips/class * classes * backgrounds * positions
        assert len(ctrl) == expected_ctrl_rows, (
            f"Expected {expected_ctrl_rows} controlled_fusion rows, got {len(ctrl)}"
        )
        valid_outcomes = {"Low synthetic score", "Needs review", "Synthetic cues flagged"}
        assert set(ctrl.outcome.unique()).issubset(valid_outcomes), (
            f"Unexpected outcomes in controlled fusion: "
            f"{set(ctrl.outcome.unique()) - valid_outcomes}"
        )
        assert ctrl.fusion_score.between(0.0, 1.0).all()

        # --- Deployed-app track (fix #2) ---
        app = pd.read_csv(temp_dir / "app_scores.csv")
        expected_app_rows = expected_ctrl_rows
        assert len(app) == expected_app_rows, (
            f"Expected {expected_app_rows} app_scores rows, got {len(app)}"
        )
        for col in ("utt_id", "label", "background_type", "leading_seconds",
                    "fusion_score", "outcome", "rejected", "rejection_reason"):
            assert col in app.columns, f"Missing app column: {col}"
        # Non-rejected rows should have valid outcomes or NaN
        non_rejected = app[~app.rejected]
        if not non_rejected.empty:
            valid_app_outcomes = valid_outcomes | {"REJECTED"}
            assert set(non_rejected.outcome.unique()).issubset(valid_outcomes), (
                f"Non-rejected outcomes not in valid set: "
                f"{set(non_rejected.outcome.unique()) - valid_outcomes}"
            )

        # --- Example WAV exports (fix #5: all 6 variants per class) ---
        for label in (0, 1):
            for btype in ("zeros", "recorded_noise"):
                for lead in (0.1, 0.5, 0.9):
                    fname = f"example_class{label}_{btype}_lead{lead:.1f}.wav"
                    assert (temp_dir / fname).exists(), (
                        f"Missing example WAV: {fname}"
                    )

        # --- Audit config ---
        cfg = json.loads((temp_dir / "audit_config.json").read_text(encoding="utf-8"))
        assert cfg["is_smoke_test"] is True
        assert "output_files" in cfg
        assert "deployed_app" in cfg["output_files"]
        assert "controlled_fusion" in cfg["output_files"]

        # --- CNN summary denominators ---
        cnn_sum = pd.read_csv(temp_dir / "cnn_summary.csv")
        assert "flip_rate" in cnn_sum.columns
        assert "clips" in cnn_sum.columns
        assert (cnn_sum.clips == 2).all(), "Summary clip counts should equal per_class=2"

        # --- noise vs zeros ---
        nvz = pd.read_csv(temp_dir / "noise_vs_zeros_scores.csv")
        assert "noise_minus_zero_score" in nvz.columns
        assert "prediction_changed" in nvz.columns

        print("  [PASSED] Placement audit smoke test passed (both tracks).")
    finally:
        shutil.rmtree(temp_dir)


def test_placement_audit_batch_size_invariance():
    """Fix #3: Scores and predictions must be identical for any batch size."""
    print("[TEST] Running placement audit batch size invariance test...")
    import shutil
    import tempfile
    from src.placement_audit import (
        score_cnn_batch, score_controlled_fusion_batch,
        build_smoke_dataset, build_all_variants, build_smoke_reviewer,
        _build_parser,
    )
    from src.models.cnn import EchoVerifyCNN
    from src.data.preprocessing import PreprocessConfig
    from src.review_policy import ReviewPolicy

    class _FakePred:
        def __init__(self, mode):
            self.operating_threshold = 0.5
            self.device = torch.device("cpu")
            self.model = EchoVerifyCNN(
                sample_rate=16000, n_mels=64, n_fft=512, hop_length=160,
            ).eval()
            self.prep_config = PreprocessConfig(mode=mode)

    policy = ReviewPolicy(
        raw_weight=0.9, trimmed_weight=0.1, intercept=0.0,
        binary_cutoff=0.516, lower_cutoff=0.248, upper_cutoff=0.574,
    )
    raw_pred = _FakePred("raw")
    trimmed_pred = _FakePred("trimmed")

    temp_dir = Path(tempfile.mkdtemp())
    try:
        selected, donors = build_smoke_dataset(temp_dir, seed=99, per_class=2, noise_donors=2)
        descriptions, variants = build_all_variants(selected, donors)

        # Score with large batch (single pass)
        scores_big, logits_big = score_cnn_batch(raw_pred, variants, batch_size=len(variants))
        # Score with batch_size=3 (multiple passes)
        scores_small, logits_small = score_cnn_batch(raw_pred, variants, batch_size=3)

        max_score_diff = float(np.abs(scores_big - scores_small).max())
        max_logit_diff = float(np.abs(logits_big - logits_small).max())
        assert max_score_diff < 1e-6, (
            f"CNN scores differ across batch sizes: max diff = {max_score_diff:.2e}"
        )
        assert max_logit_diff < 1e-6, (
            f"CNN logits differ across batch sizes: max diff = {max_logit_diff:.2e}"
        )

        # Predictions must be identical (not just scores)
        preds_big = (scores_big >= 0.5).astype(int)
        preds_small = (scores_small >= 0.5).astype(int)
        assert np.array_equal(preds_big, preds_small), (
            "Predictions differ across batch sizes!"
        )

        # Also check controlled-fusion batch invariance
        fscores_big, decs_big = score_controlled_fusion_batch(
            raw_pred, trimmed_pred, policy, variants, batch_size=len(variants)
        )
        fscores_small, decs_small = score_controlled_fusion_batch(
            raw_pred, trimmed_pred, policy, variants, batch_size=3
        )
        max_fscore_diff = float(np.abs(fscores_big - fscores_small).max())
        assert max_fscore_diff < 1e-6, (
            f"Fusion scores differ across batch sizes: max diff = {max_fscore_diff:.2e}"
        )
        assert decs_big == decs_small, "Fusion decisions differ across batch sizes!"

        print(f"  [PASSED] Batch size invariance verified "
              f"(CNN max diff: {max_score_diff:.2e}, "
              f"fusion max diff: {max_fscore_diff:.2e}).")
    finally:
        shutil.rmtree(temp_dir)


def test_placement_audit_app_consistency():
    """Fix #4: Deployed-app audit must produce same result as direct ReviewPredictor.predict().

    Uses real local checkpoints if present, otherwise uses smoke checkpoints.
    Keeps real and smoke results clearly labelled.
    """
    print("[TEST] Running deployed-app audit consistency test...")
    import shutil
    import tempfile
    from src.placement_audit import (
        score_app_sequential, verify_app_consistency,
        build_smoke_reviewer, make_variant,
        SPEECH_SAMPLES, BACKGROUND_SAMPLES, SAMPLE_RATE,
    )

    REPO_ROOT_LOCAL = Path(__file__).resolve().parents[1]
    real_raw = REPO_ROOT_LOCAL / "checkpoints" / "full_training" / "raw" / "best_model.pt"
    real_trimmed = REPO_ROOT_LOCAL / "checkpoints" / "full_training" / "trimmed" / "best_model.pt"
    real_policy = REPO_ROOT_LOCAL / "results" / "full_training" / "fusion" / "review_policy.json"
    has_real = real_raw.exists() and real_trimmed.exists() and real_policy.exists()

    # Build a small test variant (sine speech + zero background, centered)
    t = np.arange(SPEECH_SAMPLES) / SAMPLE_RATE
    speech = (0.3 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
    background = np.zeros(BACKGROUND_SAMPLES, dtype=np.float32)
    variant = make_variant(speech, background, 0.5)   # centered placement

    temp_dir = Path(tempfile.mkdtemp())
    try:
        for ckpt_label, reviewer in [
            ("smoke checkpoints",
             build_smoke_reviewer(temp_dir / "smoke")),
        ] + ([
            ("real checkpoints",
             __import__("src.predict", fromlist=["ReviewPredictor"]).ReviewPredictor(
                 real_raw, real_trimmed, real_policy,
             ))
        ] if has_real else []):

            # Score via score_app_sequential
            app_results = score_app_sequential(reviewer, [variant])
            assert len(app_results) == 1
            app_r = app_results[0]

            if app_r["rejected"]:
                # Variant was rejected by preprocessor; skip comparison
                print(f"    [{ckpt_label}] variant rejected: {app_r['rejection_reason']}")
                continue

            # Verify by calling ReviewPredictor.predict() directly
            verify_app_consistency(
                reviewer,
                variant,
                app_r["fusion_score"],
                app_r["outcome"],
                label=ckpt_label,
            )
            print(f"    [{ckpt_label}] score={app_r['fusion_score']:.6f}, "
                  f"outcome={app_r['outcome']!r}  [consistent]")

        print("  [PASSED] Deployed-app audit consistency verified.")
    finally:
        shutil.rmtree(temp_dir)


def test_placement_audit_binary_cutoff_independence():
    """Crossing the binary cutoff need not change the review outcome."""
    from src.placement_audit import _summarize_threeway

    scores = pd.DataFrame([
        ("clip", "zeros", 0.5, 0, 0.80, "Needs review", False),
        ("clip", "zeros", 0.1, 0, 0.90, "Needs review", False),
        ("clip", "zeros", 0.9, 0, 0.99, "Synthetic cues flagged", False),
    ], columns=[
        "utt_id", "background_type", "leading_seconds", "label",
        "fusion_score", "outcome", "rejected",
    ])
    summary = _summarize_threeway(scores, binary_cutoff=0.85).set_index("leading_seconds")
    assert summary.loc[0.1, "binary_flip_rate"] == 1
    assert summary.loc[0.1, "flag_change_rate"] == 0
    assert summary.loc[0.1, "outcome_change_rate"] == 0
    assert summary.loc[0.9, "flag_change_rate"] == 1
    assert summary.loc[0.9, "outcome_change_rate"] == 1
    print("  [PASSED] Audit binary cutoff is independent of the review cutoffs")


def test_optional_transcription_review():
    """Exercise the CLI contract without model downloads or a database connection."""
    from contextlib import redirect_stdout
    from types import SimpleNamespace
    from unittest.mock import MagicMock, Mock, patch

    from src import transcribe_review

    content = b"test audio"
    pcm = np.zeros(32_000, dtype="<f4").tobytes()
    predictor = Mock(
        policy=SimpleNamespace(binary_cutoff=0.84, lower_cutoff=0.42, upper_cutoff=0.98),
    )
    predictor.predict.return_value = {"decision": "Needs review", "score": 0.8}
    transcriber = Mock()
    transcriber.transcribe.return_value = {"text": " Sample text. ", "language": "en"}
    whisper = SimpleNamespace(load_model=Mock(return_value=transcriber))
    client = MagicMock()
    collection = client.__enter__.return_value["echoverify"]["reviews"]
    collection.insert_one.return_value.inserted_id = "test-id"
    mongo = SimpleNamespace(MongoClient=Mock(return_value=client))
    mongo_errors = SimpleNamespace(PyMongoError=RuntimeError)

    with tempfile.TemporaryDirectory() as directory:
        audio_path = Path(directory) / "sample.wav"
        audio_path.write_bytes(content)
        argv = ["transcribe_review", str(audio_path)]
        with (
            patch.dict(sys.modules, {"whisper": whisper, "pymongo": mongo, "pymongo.errors": mongo_errors}),
            patch.dict("os.environ", {"ECHOVERIFY_MONGODB_URI": "mongodb://test"}),
            patch.object(transcribe_review, "ReviewPredictor", return_value=predictor),
            patch.object(transcribe_review.subprocess, "run", return_value=SimpleNamespace(stdout=pcm)) as ffmpeg,
            patch.object(sys, "argv", argv),
            redirect_stdout(io.StringIO()) as output,
        ):
            transcribe_review.main()
            document = json.loads(output.getvalue())
            mongo.MongoClient.assert_not_called()
            predictor.predict.assert_called_once_with(content)
            assert ffmpeg.call_args.kwargs["input"] == content
            standardized = transcriber.transcribe.call_args.args[0]
            assert standardized.size == 32_000 and standardized.dtype == np.float32
            assert document["audio"]["duration_seconds"] == 2
            assert document["transcript"]["text"] == "Sample text."
            assert document["screening"]["outcome"] == "Needs review"

            argv.append("--save")
            transcribe_review.main()
            collection.insert_one.assert_called_once()
            saved = collection.insert_one.call_args.args[0]
            assert saved["transcript"] == document["transcript"]
            assert saved["audio"] == document["audio"]
            assert saved["screening"] == document["screening"]
            assert saved["created_at"].tzinfo is not None
    print("  [PASSED] Optional transcription review and explicit MongoDB save contract")


if __name__ == "__main__":
    test_regression_spectrogram_batch_independence()
    test_regression_silence_boundaries()
    test_regression_threshold_and_precision()
    test_regression_silence_baseline_and_alignment()
    test_regression_dataset_path_resolution()
    test_stratified_manifest()
    test_cnn_architecture()
    test_end_to_end_inference()
    test_placement_audit_smoke()
    test_placement_audit_batch_size_invariance()
    test_placement_audit_app_consistency()
    test_placement_audit_binary_cutoff_independence()
    test_optional_transcription_review()
    print("\nALL ECHOVERIFY PIPELINE & REGRESSION TESTS PASSED SUCCESSFULLY! [OK]")
