"""Local Streamlit interface for EchoVerify audio deepfake screening."""
from __future__ import annotations

import base64
import hashlib
import html
import io
import math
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
AUDIO_MIME_TYPES = {"FLAC": "audio/flac", "MP3": "audio/mpeg", "OGG": "audio/ogg"}
SCREENING_OUTCOMES = {
    "Low synthetic score": (
        "low", "The model found weaker synthetic cues. Check the source independently.",
    ),
    "Needs review": (
        "review", "The score is inside the review range. Check the original recording and its source.",
    ),
    "Synthetic cues flagged": (
        "flagged", "The score meets or exceeds the upper cutoff. Verify the source before acting on the flag.",
    ),
}
RESULT_EXPLANATIONS = {
    "Low synthetic score": "This recording may be genuine. Check the original source before relying on it.",
    "Needs review": "The model is unsure whether the speech is genuine or AI-generated. Check the original source.",
    "Synthetic cues flagged": "This recording may contain AI-generated speech. Verify the source before acting on this prediction.",
}


@st.cache_resource
def load_predictor(raw: Path, trimmed: Path, policy: Path, revisions: Tuple[Tuple[int, int], ...]) -> ReviewPredictor:
    """Load ReviewPredictor, caching based on file revisions for auto-reload on change."""
    return ReviewPredictor(raw, trimmed, policy)


def validate_audio(content: bytes) -> sf.SoundFile:
    """Validate audio bytes for format, length, and readability."""
    if not content:
        raise ValueError("This file is empty. Choose a WAV, FLAC, MP3, or OGG recording.")
    if len(content) > MAX_BYTES:
        raise ValueError("This file is over 25 MB. Upload a smaller excerpt.")
    try:
        metadata = sf.info(io.BytesIO(content))
    except (sf.LibsndfileError, ValueError, RuntimeError) as error:
        raise ValueError("This recording could not be opened. Try a WAV, FLAC, MP3, or OGG file.") from error
    if metadata.format not in VALID_FORMATS or metadata.frames < 1:
        raise ValueError(f"Unsupported format '{metadata.format}'. Choose WAV, FLAC, MP3, or OGG.")
    if metadata.duration > MAX_SECONDS:
        raise ValueError(f"Recording exceeds 60 seconds ({metadata.duration:.1f} s). Upload a shorter excerpt.")
    return metadata


def plot_audio(result: dict, sample_rate: int, chart: str) -> plt.Figure:
    """Plot the selected model input with its time axis in seconds."""
    waveform = result["processed_waveform"]
    duration = len(waveform) / sample_rate
    fig, axis = plt.subplots(figsize=(9, 2.5), layout="constrained", facecolor="#faf8f3")
    axis.set_facecolor("#faf8f3")
    if chart == "Waveform":
        axis.plot(np.arange(len(waveform)) / sample_rate, waveform, color="#413451", linewidth=0.8)
        axis.set_ylabel("Amplitude")
        axis.grid(True, color="#d7d1c7", linewidth=0.6)
    else:
        spectrogram = result["log_mel_spectrogram"]
        axis.imshow(spectrogram, aspect="auto", origin="lower", cmap="magma",
                    extent=(0, duration, 0, len(spectrogram)))
        axis.set_ylabel("Mel band")
    axis.set(xlabel="Time (s)", xlim=(0, duration))
    axis.spines[["top", "right"]].set_visible(False)
    return fig


def show_result(result: dict, predictor: ReviewPredictor) -> None:
    """Display the screening decision and its policy thresholds."""
    decision = result["decision"]
    tone, _ = SCREENING_OUTCOMES.get(decision, ("review", ""))
    explanation = RESULT_EXPLANATIONS.get(decision, "Check the original recording and where it came from.")
    st.markdown(
        f'<div class="ev-result"><span class="ev-outcome ev-{tone}">{html.escape(decision)}</span>'
        f'<div class="ev-score">{result["score"]:.4f}</div>'
        '<div class="ev-score-label">Synthetic speech score</div>'
        f'<p class="ev-score-explanation">{html.escape(explanation)}</p></div>',
        unsafe_allow_html=True,
    )
    policy = predictor.policy
    with st.expander("Score interpretation"):
        st.write(f"Review range: [{policy.lower_cutoff:.4f}, {policy.upper_cutoff:.4f})")
        st.write(f"Binary benchmark cutoff: {policy.binary_cutoff:.4f}")
        st.caption(
            "A higher score means the model found stronger synthetic speech cues. "
            "Interpret the score using the review range above."
        )


def show_audio_details(result: dict, predictor: ReviewPredictor) -> None:
    with st.container(border=True, key="audio-details"):
        st.subheader("Audio details")
        charts, views = st.columns(2)
        chart = charts.radio("Chart", ["Waveform", "Spectrogram"], horizontal=True)
        view_name = views.radio("Model input", ["Raw", "Trimmed"], horizontal=True)
        mode = view_name.lower()
        view = result[mode]
        silence = view["silence_metadata"]
        fig = plot_audio(view, getattr(predictor, mode).prep_config.sample_rate, chart)
        try:
            st.pyplot(fig)
        finally:
            plt.close(fig)
        with st.expander("Model input metrics"):
            st.write(f"View score: {view['raw_score']:.4f} · Logit: {view['logit']:.3f}")
            st.write(
                f"Leading quiet: {silence['lead_silence_sec']:.2f} s · "
                f"Trailing quiet: {silence['trail_silence_sec']:.2f} s"
            )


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


def navigate(view: str) -> None:
    """Set the route before Streamlit reruns the page."""
    if view == "landing":
        st.query_params.pop("view", None)
    else:
        st.query_params["view"] = view


def show_header(view: str) -> None:
    with st.container(
        key="site-navigation",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.button(
            "EchoVerify", key="nav-home", type="tertiary",
            on_click=navigate, args=("landing",),
        )
        with st.container(horizontal=True, width="content", vertical_alignment="center"):
            st.button(
                "How it works", key="nav-guide", type="tertiary",
                on_click=navigate, args=("guide",),
            )
            if view != "analysis":
                st.button(
                    "Analyze audio", key="nav-analysis", type="primary",
                    on_click=navigate, args=("analysis",),
                )


def show_landing() -> None:
    bars = []
    for index in range(111):
        x = index / 110
        envelope = math.sin(math.pi * x) ** 0.8
        texture = abs(math.sin(12.8 * x + 0.5)) ** 1.6
        height = 1.5 + envelope * (7 + 86 * texture) * (0.79 + 0.21 * math.cos(index * 1.71))
        bars.append(f'<i style="--height:{height:.2f}%;--phase:{index * -0.046:.3f}s"></i>')
    st.markdown(
        '<section class="ev-hero">'
        '<div class="ev-hero-copy"><h1>Screen audio for<br>synthetic speech.</h1>'
        '<p>Check a voice note or speech clip for signs of AI-generated audio. '
        'Use the result to decide whether to verify the source more closely.</p>'
        '<a class="ev-action ev-hero-action" href="?view=analysis" target="_self">Analyze audio</a></div>'
        '<div class="ev-art" aria-hidden="true"><div class="ev-glow"></div>'
        '<div class="ev-orbit"></div><div class="ev-wave">'
        + "".join(bars) + '</div></div></section>',
        unsafe_allow_html=True,
    )


def show_guide_visual(step: str) -> None:
    """Overlay the guide's numbered callouts at the matching screenshot locations."""
    screenshot = Path(__file__).with_name("guide_assets") / f"{step}.png"
    if screenshot.is_file():
        alt, callouts = {
            "upload": ("Recording panel. 1: Upload. 2: Analyze recording.", [(14.6, 50), (18, 75)]),
            "result": (
                "Screening result. 1: Needs review. 2: Synthetic speech score of 0.6467. "
                "3: Score interpretation.",
                [(69.5, 27), (73, 42), (74.5, 75)],
            ),
            "details": (
                "Audio details. 1: Waveform or Spectrogram. 2: Raw or Trimmed model input.",
                [(21.5, 22), (64, 22)],
            ),
        }[step]
        marks = "".join(
            f'<span aria-hidden="true" style="left:{x}%;top:{y}%">{number}</span>'
            for number, (x, y) in enumerate(callouts, start=1)
        )
        image = base64.b64encode(screenshot.read_bytes()).decode("ascii")
        st.markdown(
            f'<figure class="ev-guide-screenshot"><img src="data:image/png;base64,{image}" '
            f'alt="{html.escape(alt, quote=True)}">{marks}</figure>',
            unsafe_allow_html=True,
        )
        return

    previews = {
        "upload": (
            '<div class="ev-guide-card-title">Recording</div>'
            '<div class="ev-guide-callout"><strong>1</strong> Upload a recording</div>'
            '<div class="ev-guide-drop"><span aria-hidden="true">↑</span> '
            'Drag and drop a file or browse</div>'
            '<div class="ev-guide-callout"><strong>2</strong> Analyze recording</div>'
        ),
        "result": (
            '<div class="ev-guide-card-title">Screening result</div>'
            '<div class="ev-guide-callout"><strong>1</strong> '
            '<span class="ev-outcome ev-review">Needs review</span></div>'
            '<div class="ev-guide-callout"><strong>2</strong> '
            '<div><div class="ev-guide-score">0.6467</div>Synthetic speech score</div></div>'
            '<div class="ev-guide-callout"><strong>3</strong> Score interpretation</div>'
        ),
        "details": (
            '<div class="ev-guide-card-title">Audio details</div>'
            '<div class="ev-guide-callout"><strong>1</strong> Waveform · Spectrogram</div>'
            '<div class="ev-guide-callout"><strong>2</strong> Raw · Trimmed</div>'
        ),
    }
    st.markdown(
        '<figure class="ev-guide-visual">' + previews[step]
        + '<figcaption>Illustration of the EchoVerify interface</figcaption></figure>',
        unsafe_allow_html=True,
    )


def show_guide() -> None:
    st.title("How EchoVerify works")
    st.markdown(
        '<p class="ev-guide-intro">A voice note can sound convincing even when it was generated '
        'or altered. EchoVerify checks for synthetic speech cues so you can decide whether '
        'a recording needs a closer look. It works best as an early screening step alongside '
        'checks on where the recording came from.</p>',
        unsafe_allow_html=True,
    )

    with st.container(key="guide-upload", border=True):
        instructions, visual = st.columns([1, 1.55], gap="medium")
        with instructions:
            st.subheader("1. Upload and analyze a recording")
            st.markdown(
                "**1. Upload a recording.** Choose a voice note or speech clip with clear speech. "
                "EchoVerify accepts WAV, FLAC, MP3, and OGG files up to 60 seconds and 25 MB.\n\n"
                "**2. Analyze recording.** Play the clip if you want to check you have the right file, "
                "then select **Analyze recording**. EchoVerify combines scores from two views of "
                "the clip, one that retains its edges and one with quiet edges trimmed."
            )
        with visual:
            show_guide_visual("upload")

    with st.container(key="guide-result", border=True):
        instructions, visual = st.columns([1, 1.55], gap="medium")
        with instructions:
            st.subheader("2. Read the screening result")
            st.markdown(
                "**1. Outcome.** Start here. The label tells you how the score compares with "
                "the model’s review cutoffs.\n\n"
                "**2. Score.** Higher values indicate stronger synthetic cues. "
                "**0.6467** is an uncalibrated model score and should be compared with the cutoffs.\n\n"
                "**3. Score interpretation.** Open this panel to see the review range for "
                "the selected model. In the example, 0.6467 falls inside the full-training "
                "model’s range of 0.4182 to below 0.9777, so the outcome is **Needs review**."
            )
        with visual:
            show_guide_visual("result")

    with st.container(key="guide-details", border=True):
        instructions, visual = st.columns([1, 1.55], gap="medium")
        with instructions:
            st.subheader("3. Inspect the audio")
            st.markdown(
                "**1. Chart.** Choose **Waveform** to see amplitude over time or **Spectrogram** "
                "to see how the frequency content changes.\n\n"
                "**2. Model input.** Choose **Raw** to inspect the input with its quiet edges retained, "
                "or **Trimmed** to see what the model received after quiet edges were removed."
            )
            st.caption("The charts visualize model inputs. Use the recording’s source and context to verify it.")
        with visual:
            show_guide_visual("details")

    st.subheader("4. Decide what to check next")
    outcomes = st.columns(3, gap="medium", border=True)
    for column, (outcome, (tone, message)) in zip(outcomes, SCREENING_OUTCOMES.items()):
        with column:
            st.markdown(
                f'<span class="ev-outcome ev-{tone}">{html.escape(outcome)}</span>',
                unsafe_allow_html=True,
            )
            st.write(message)
    st.write(
        "If a recording matters, compare it with the original source, confirm with the speaker "
        "through a trusted channel when possible, and check whether editing or background noise "
        "could explain what you hear."
    )
    st.markdown(
        '<div class="ev-guide-action"><a class="ev-action" href="?view=analysis" '
        'target="_self">Analyze audio</a></div>',
        unsafe_allow_html=True,
    )


def show_workspace() -> None:
    st.title("Audio analysis")
    st.write("Screen a voice note or speech clip for synthetic speech cues.")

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

    inputs, findings = st.columns([1.25, 1], gap="medium", border=True)
    with inputs:
        with st.container(key="recording-panel"):
            st.subheader("Recording")
            upload = st.file_uploader(
                "Upload a recording",
                type=["wav", "flac", "mp3", "ogg"]
            )
            st.caption("WAV, FLAC, MP3, or OGG · Up to 60 seconds and 25 MB")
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
                    mime = AUDIO_MIME_TYPES.get(metadata.format, "audio/wav")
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
        with st.container(key="result-panel"):
            st.subheader("Screening result")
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
                st.caption("Upload a recording and select Analyze recording. You’ll see a score and a screening outcome.")

    if "analysis" in st.session_state:
        show_audio_details(st.session_state["analysis"], predictor)
    st.caption(
        "Background noise, recording conditions, and unfamiliar synthesis methods can affect scores. "
        "Verify results independently. Uploads are processed in memory on the app host."
    )


def main() -> None:
    st.set_page_config(page_title="EchoVerify", layout="wide", initial_sidebar_state="collapsed")
    styles = Path(__file__).with_name("echoverify.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{styles}</style>", unsafe_allow_html=True)

    view = st.query_params.get("view", "landing")
    show_header(view)
    if view == "analysis":
        show_workspace()
    elif view == "guide":
        show_guide()
    else:
        show_landing()


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        app_file = str(Path(__file__).resolve())
        print(f"Starting Streamlit server for EchoVerify: {app_file}")
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", app_file]))
    else:
        main()
