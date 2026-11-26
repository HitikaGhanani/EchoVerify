"""Local Streamlit interface for EchoVerify audio deepfake screening."""
from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

from src.predict import ReviewPredictor

MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 60
VALID_FORMATS = {"WAV", "WAVEX", "FLAC", "MP3", "OGG"}


@st.cache_resource
def load_predictor(raw: Path, trimmed: Path, policy: Path, revisions: Tuple[Tuple[int, int], ...]) -> ReviewPredictor:
    """Load ReviewPredictor, caching based on file revisions for auto-reload on change."""
    return ReviewPredictor(raw, trimmed, policy)


def validate_audio(content: bytes) -> sf.SoundFile:
    """Validate audio bytes for format, length, and readability."""
    if not content:
        raise ValueError("This file is empty. Choose a WAV, FLAC, or MP3 recording.")
    if len(content) > MAX_BYTES:
        raise ValueError("This file is over 25 MB. Upload a smaller excerpt.")
    try:
        metadata = sf.info(io.BytesIO(content))
    except (sf.LibsndfileError, ValueError, RuntimeError) as error:
        raise ValueError("This recording could not be opened. Export it as WAV, FLAC, or MP3 and try again.") from error
    if metadata.format not in VALID_FORMATS or metadata.frames < 1:
        raise ValueError(f"Unsupported format '{metadata.format}'. Choose a WAV, FLAC, or MP3 recording.")
    if metadata.duration > MAX_SECONDS:
        raise ValueError(f"Recording exceeds 60 seconds ({metadata.duration:.1f} s). Upload a shorter excerpt.")
    return metadata


def plot_audio(result: dict, sample_rate: int) -> plt.Figure:
    """Plot waveform and log-Mel spectrogram for the processed audio."""
    waveform = result["processed_waveform"]
    spectrogram = result["log_mel_spectrogram"]
    duration = len(waveform) / sample_rate
    fig, (wave, mel) = plt.subplots(2, 1, figsize=(9, 4.0), sharex=True, layout="constrained")

    wave.plot(np.arange(len(waveform)) / sample_rate, waveform, color="#17776b", linewidth=0.7)
    wave.set(ylabel="Amplitude", title="Model input waveform")
    wave.grid(True, linestyle="--", alpha=0.3)

    mel.imshow(spectrogram, aspect="auto", origin="lower", cmap="viridis",
               extent=(0, duration, 0, len(spectrogram)))
    mel.set(xlabel="Time (s)", ylabel="Mel band", title="Log Mel spectrogram", xlim=(0, duration))
    return fig


def show_result(result: dict, predictor: ReviewPredictor) -> None:
    """Display decision, scores, and acoustic views."""
    decision = result["decision"]
    message = {
        "Synthetic cues flagged": "Review the recording's source and provenance before acting on this flag.",
        "Low synthetic score": "The score fell below the review range. Verify the source independently.",
        "Needs review": "The score fell inside the review range. Check the source or try a clearer excerpt.",
    }.get(decision, "Review the recording independently.")

    if decision == "Synthetic cues flagged":
        st.error(f"### {decision}")
    elif decision == "Needs review":
        st.warning(f"### {decision}")
    else:
        st.success(f"### {decision}")

    st.write(message)

    col1, col2, col3 = st.columns(3)
    col1.metric("Synthetic Speech Score", f"{result['score']:.4f}")
    policy = predictor.policy
    col2.metric("Review Range", f"[{policy.lower_cutoff:.3f}, {policy.upper_cutoff:.3f})")
    col3.metric("Binary Threshold", f"{policy.binary_cutoff:.4f}")

    st.caption("Scores are uncalibrated model outputs. Scores within the review range require human or secondary verification.")

    with st.expander("Inspect audio and model scores", expanded=True):
        raw_tab, trimmed_tab = st.tabs(["Raw view", "Trimmed view"])
        for tab, mode in ((raw_tab, "raw"), (trimmed_tab, "trimmed")):
            with tab:
                view = result[mode]
                sil = view["silence_metadata"]
                scol1, scol2, scol3, scol4 = st.columns(4)
                scol1.metric("View Score", f"{view['raw_score']:.4f}")
                scol2.metric("Raw Logit", f"{view['logit']:.3f}")
                scol3.metric("Leading Quiet", f"{sil['lead_silence_sec']:.2f} s")
                scol4.metric("Trailing Quiet", f"{sil['trail_silence_sec']:.2f} s")

                fig = plot_audio(view, getattr(predictor, mode).prep_config.sample_rate)
                st.pyplot(fig)
                plt.close(fig)


def get_default_paths() -> Tuple[Path, Path, Path]:
    """Resolve raw checkpoint, trimmed checkpoint, and review policy paths."""
    names = ("ECHOVERIFY_RAW_CHECKPOINT", "ECHOVERIFY_TRIMMED_CHECKPOINT", "ECHOVERIFY_REVIEW_POLICY")
    if all(os.environ.get(name) for name in names):
        return tuple(Path(os.environ[name]) for name in names)

    candidates = [
        # Full training run
        (
            REPO_ROOT / "checkpoints/full_training/raw/best_model.pt",
            REPO_ROOT / "checkpoints/full_training/trimmed/best_model.pt",
            REPO_ROOT / "results/full_training/fusion/review_policy.json",
        ),
        # Subset baseline run
        (
            REPO_ROOT / "checkpoints/raw/best_model.pt",
            REPO_ROOT / "checkpoints/trimmed/best_model.pt",
            REPO_ROOT / "results/subset_fusion/review_policy.json",
        ),
        # Fallback from run_outputs
        (
            REPO_ROOT / "EchoVerify_run_outputs/checkpoints/raw/best_model.pt",
            REPO_ROOT / "EchoVerify_run_outputs/checkpoints/trimmed/best_model.pt",
            REPO_ROOT / "results/subset_fusion/review_policy.json",
        ),
    ]

    for candidate in candidates:
        if all(path.is_file() for path in candidate):
            return candidate

    return candidates[0]


def main():
    st.set_page_config(page_title="EchoVerify", layout="wide", initial_sidebar_state="expanded")
    st.markdown("""
    <style>
    .stMainBlockContainer {max-width: 1120px; padding-top: 3.2rem;}
    h1 {letter-spacing: -0.05em;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-radius: 16px;}
    </style>
    """, unsafe_allow_html=True)

    st.title("EchoVerify")
    st.markdown(
        "**Robust Deep Learning for Audio Deepfake Screening: "
        "Silence-Shortcut Audit & Practical Detection**"
    )

    st.caption(
        "Screening Disclaimer: EchoVerify is an experimental research and screening tool. "
        "Scores are uncalibrated model outputs and do not constitute definitive forensic certification. "
        "Always corroborate results with independent source and context verification."
    )

    # Sidebar: Model configuration
    st.sidebar.header("Model Configuration")

    full_paths = (
        REPO_ROOT / "checkpoints/full_training/raw/best_model.pt",
        REPO_ROOT / "checkpoints/full_training/trimmed/best_model.pt",
        REPO_ROOT / "results/full_training/fusion/review_policy.json",
    )
    subset_paths = (
        REPO_ROOT / "checkpoints/raw/best_model.pt",
        REPO_ROOT / "checkpoints/trimmed/best_model.pt",
        REPO_ROOT / "results/subset_fusion/review_policy.json",
    )

    suite_options = []
    if all(p.is_file() for p in full_paths):
        suite_options.append("Full Training (Official Eval)")
    if all(p.is_file() for p in subset_paths):
        suite_options.append("Subset Baseline")
    suite_options.append("Custom Paths")

    suite_choice = st.sidebar.selectbox("Model Suite", suite_options, index=0)

    if suite_choice == "Full Training (Official Eval)":
        paths = full_paths
    elif suite_choice == "Subset Baseline":
        paths = subset_paths
    else:
        defaults = get_default_paths()
        raw_input = st.sidebar.text_input("Raw Checkpoint", value=str(defaults[0]))
        trimmed_input = st.sidebar.text_input("Trimmed Checkpoint", value=str(defaults[1]))
        policy_input = st.sidebar.text_input("Review Policy", value=str(defaults[2]))
        paths = (Path(raw_input), Path(trimmed_input), Path(policy_input))

    predictor: Optional[ReviewPredictor] = None
    revisions = None
    missing_paths = [p for p in paths if not p.is_file()]

    if missing_paths:
        st.sidebar.error("One or more model files were not found:")
        for mp in missing_paths:
            st.sidebar.code(str(mp))
        st.info("Model files are missing. Check the sidebar paths or run the training and review policy pipeline.")
    else:
        try:
            revisions = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
            predictor = load_predictor(*paths, revisions)
            st.sidebar.success("Model suite loaded successfully.")
            st.sidebar.caption(
                f"Review cutoffs: {predictor.policy.lower_cutoff:.3f} - {predictor.policy.upper_cutoff:.3f}\n\n"
                f"Binary threshold: {predictor.policy.binary_cutoff:.3f}"
            )
        except Exception as error:
            st.error(f"EchoVerify could not load the model suite: {error}")
            st.sidebar.code(str(error))

    inputs, findings = st.columns([1, 1], gap="large")
    with inputs:
        with st.container(border=True):
            st.subheader("Audio recording")
            upload = st.file_uploader(
                "Choose a WAV, FLAC, or MP3 recording",
                type=["wav", "flac", "mp3", "ogg"]
            )
            st.caption("Up to 60 seconds and 25 MB. Choose a clip with clear speech.")
            content = None
            upload_key = None
            if upload is not None:
                try:
                    content = upload.getvalue()
                    metadata = validate_audio(content)
                except ValueError as error:
                    st.error(str(error))
                    content = None
                if content is not None:
                    upload_key = (hashlib.sha256(content).hexdigest(), paths, revisions)
                    st.caption(f"{metadata.duration:.1f} s · {metadata.samplerate:,} Hz · {metadata.format}")
                    mime = "audio/flac" if metadata.format == "FLAC" else ("audio/mp3" if metadata.format == "MP3" else "audio/wav")
                    st.audio(content, format=mime)
            analyze = st.button(
                "Analyze recording",
                type="primary",
                disabled=content is None or predictor is None,
            )

    if st.session_state.get("analysis_key") != upload_key:
        st.session_state.pop("analysis", None)
        st.session_state["analysis_key"] = upload_key

    with findings:
        with st.container(border=True):
            st.caption("SCREENING RESULT")
            if analyze:
                with st.spinner("Analyzing both audio views..."):
                    try:
                        st.session_state["analysis"] = predictor.predict(content)
                    except (ValueError, RuntimeError) as error:
                        st.session_state.pop("analysis", None)
                        st.error(f"Could not analyze this clip. Try a clear speech excerpt. {error}")
            if "analysis" in st.session_state:
                show_result(st.session_state["analysis"], predictor)
            else:
                st.subheader("Awaiting analysis")
                st.write("Choose a recording and select Analyze recording to see its score and review status.")

    st.caption("Research prototype. Audio is processed on the app's host. This app does not write uploads to disk.")
    with st.expander("How to interpret a screening result"):
        st.write(
            "EchoVerify evaluates both the raw input and an edge-trimmed view to audit boundary silence shortcuts. "
            "Scores near the decision boundary fall into the 'Needs review' range. Always corroborate automated results "
            "with independent source verification, as background noise, recording conditions, and unseen synthesis techniques "
            "can shift classifier scores."
        )


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        app_file = str(Path(__file__).resolve())
        print(f"Starting Streamlit server for EchoVerify: {app_file}")
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", app_file]))
    else:
        main()
