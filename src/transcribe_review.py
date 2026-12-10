"""Screen a recording, transcribe it locally, and optionally save the result."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.predict import ReviewPredictor


SAMPLE_RATE = 16_000
MAX_DURATION = 60
MAX_BYTES = 25 * 1024 * 1024


def standardize_for_transcription(content: bytes) -> np.ndarray:
    """Decode audio to mono 16 kHz float PCM in memory."""
    if not 0 < len(content) <= MAX_BYTES:
        raise ValueError("Use an audio file between 1 byte and 25 MB.")
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-protocol_whitelist", "pipe", "-i", "pipe:0",
                "-map", "0:a:0", "-t", str(MAX_DURATION + 1),
                "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
            ],
            input=content,
            capture_output=True,
            check=True,
            timeout=30,
        )
    except FileNotFoundError as error:
        raise RuntimeError("Install FFmpeg and make it available on PATH.") from error
    except subprocess.CalledProcessError as error:
        raise ValueError("FFmpeg could not decode an audio stream from this file.") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("FFmpeg timed out. Try a shorter recording.") from error

    waveform = np.frombuffer(result.stdout, dtype="<f4").copy()
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("The decoded audio is empty or contains invalid samples.")
    if waveform.size > SAMPLE_RATE * MAX_DURATION:
        raise ValueError("Use a recording no longer than 60 seconds.")
    return waveform


def review_and_transcribe(content: bytes, predictor: ReviewPredictor, transcriber) -> dict:
    """Transcribe standardized audio while screening the original recording."""
    waveform = standardize_for_transcription(content)
    screening = predictor.predict(content)
    transcript = transcriber.transcribe(waveform, task="transcribe", fp16=False)
    return {
        "audio": {
            "input_bytes": len(content),
            "transcription_sample_rate_hz": SAMPLE_RATE,
            "duration_seconds": waveform.size / SAMPLE_RATE,
        },
        "transcript": {
            "text": transcript["text"].strip(),
            "language": transcript.get("language"),
        },
        "screening": {
            "outcome": screening["decision"],
            "score": screening["score"],
            "binary_cutoff": predictor.policy.binary_cutoff,
            "lower_review_cutoff": predictor.policy.lower_cutoff,
            "upper_review_cutoff": predictor.policy.upper_cutoff,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Local WAV, FLAC, MP3, or OGG recording")
    parser.add_argument("--raw", type=Path, default=Path("checkpoints/full_training/raw/best_model.pt"))
    parser.add_argument("--trimmed", type=Path, default=Path("checkpoints/full_training/trimmed/best_model.pt"))
    parser.add_argument("--policy", type=Path, default=Path("results/full_training/fusion/review_policy.json"))
    parser.add_argument("--whisper-model", default="base", help="Name of a local Whisper model to load")
    parser.add_argument("--save", action="store_true", help="Store the transcript, audio metadata, and screening result in MongoDB")
    args = parser.parse_args()

    uri = os.environ.get("ECHOVERIFY_MONGODB_URI")
    if args.save and not uri:
        parser.error("Set ECHOVERIFY_MONGODB_URI before using --save.")
    try:
        import whisper
    except ImportError:
        parser.exit(1, "Install the optional dependency with python -m pip install openai-whisper.\n")
    if args.save:
        try:
            from pymongo import MongoClient
            from pymongo.errors import PyMongoError
        except ImportError:
            parser.exit(1, "Install the optional dependency with python -m pip install 'pymongo>=4.2'.\n")

    try:
        with args.audio.open("rb") as audio:
            content = audio.read(MAX_BYTES + 1)
        if not 0 < len(content) <= MAX_BYTES:
            raise ValueError("Use an audio file between 1 byte and 25 MB.")
        predictor = ReviewPredictor(args.raw, args.trimmed, args.policy)
        transcriber = whisper.load_model(args.whisper_model)
        report = review_and_transcribe(content, predictor, transcriber)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Could not process the recording: {error}\n")

    report["transcript"]["model"] = args.whisper_model
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if args.save:
        try:
            with MongoClient(uri, timeoutMS=5000) as client:
                saved = client["echoverify"]["reviews"].insert_one(
                    {**report, "created_at": datetime.now(timezone.utc)}
                )
        except (PyMongoError, ValueError):
            parser.exit(1, "The report was printed, but the MongoDB write could not be confirmed. Check your connection and permissions.\n")
        print(f"MongoDB review ID: {saved.inserted_id}")


if __name__ == "__main__":
    main()
