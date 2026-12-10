# EchoVerify

EchoVerify screens voice recordings for synthetic speech. It also tests whether changes in quiet audio around the same spoken words can change the detector's result. EchoVerify combines a raw audio view with an edge trimmed view and adds a review range for scores near the decision boundary.

## Run the prototype

To browse the results without training or setting up Python, open the [executed evaluation notebook](notebooks/echoverify_benchmark.ipynb) or the [full dataset results](results/full_training/summary/).

To run the Streamlit app, use Python 3.11 or newer. Create and activate a virtual environment before installing the dependencies.

```bash
python -m venv .venv
```

Use `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

The app runs on a CPU with the two trained checkpoints and their matching review policy. Place the trained weights under `checkpoints/full_training/` and use the matching policy under `results/full_training/fusion/`. A source checkout requires a separate copy of the checkpoints.

```bash
python -m pip install -r requirements.txt
python -m streamlit run ui/app.py --server.address 127.0.0.1 --server.maxUploadSize 25
```

Open [the local app](http://localhost:8501) and select **Analyze audio**. Upload a WAV, FLAC, MP3, or OGG file and select **Analyze recording**. The app accepts up to 60 seconds and 25 MB. It reports **Low synthetic score**, **Needs review**, or **Synthetic cues flagged** and provides waveform and spectrogram views for both model inputs. Set `ECHOVERIFY_RAW_CHECKPOINT`, `ECHOVERIFY_TRIMMED_CHECKPOINT`, and `ECHOVERIFY_REVIEW_POLICY` together to prefill alternate paths under **Custom Paths** in the sidebar.

## Full dataset results

| Official Eval (71,237 recordings) | Raw CNN (subset) | Raw CNN (full) | Trimmed CNN (full) | Fusion (full) |
| :--- | ---: | ---: | ---: | ---: |
| ROC-AUC | 0.9423 | 0.9622 | 0.8664 | 0.9675 |
| Equal error rate | 12.26% | 7.48% | 20.71% | 7.33% |
| Accuracy | 84.37% | 88.27% | 72.40% | 83.35% |
| Genuine clips flagged | 5.22% | 0.53% | 10.01% | 0.26% |
| Synthetic clips missed | 16.83% | 13.02% | 29.62% | 18.54% |

Development data selected the binary thresholds. The full-data raw model flagged 345 fewer genuine recordings and missed 2,435 fewer synthetic recordings than the subset-trained raw model. Fusion weighted the raw and trimmed logits 70% and 30%. Its binary cutoff gave a lower genuine flag rate and a higher synthetic miss rate than the full-data raw model. The app uses the three-way fusion policy, which referred 24.36% of all Eval recordings, flagged 5 genuine recordings, and gave 6,221 synthetic recordings a low score. [Full-data ROC comparison](results/full_training/summary/roc_comparison.png) · [Fusion metrics](results/full_training/fusion/heldout_metrics.json)

## Reproduce the archived subset experiments

Run the evaluation notebook at [notebooks/echoverify_benchmark.ipynb](notebooks/echoverify_benchmark.ipynb) or reproduce the model selection, evaluation, attack breakdown, and placement audit from the saved scores.

```bash
python -m src.refine
```

The refinement pairs raw and trimmed logits by recording, joins speaker IDs from the development manifest, and holds out six development speakers for selection and threshold fitting. It compares raw-only scoring, weighted logit blends, and a fitted logistic model. The selected blend weights the raw and trimmed logits 90% and 10%, respectively. The official Eval audio is unnecessary for this score-based replay.

See [evaluation outputs](results/subset_fusion/) for the full metrics, placement comparison, and results by attack.

## Optional full dataset training

Use the [ASVspoof 2019 Logical Access data](https://www.asvspoof.org/index2019.html). Set `DATA` to the extracted folder containing `ASVspoof2019_LA_cm_protocols` and the Train, Dev, and Eval audio folders. These Bash examples use full Train (25,380 clips), full Dev (24,844 clips), and full Eval (71,237 clips). Use `--device cpu` to run on a machine without CUDA. On Windows PowerShell, assign each variable using `$DATA = '...'`, `$RUN = '...'`, and `$CKPT = '...'`.

```bash
DATA=/path/to/LA
RUN=results/full_training
CKPT=checkpoints/full_training

python -m src.train --data-root "$DATA" --mode raw --epochs 3 --max-train-samples 0 --max-dev-samples 0 --device cuda --output-dir "$RUN/raw" --checkpoint-dir "$CKPT/raw"
python -m src.evaluate --data-root "$DATA" --checkpoint "$CKPT/raw/best_model.pt" --split eval --max-samples 0 --device cuda --output-dir "$RUN/raw/heldout"
python -m src.compare_full_run --candidate "$RUN/raw/heldout" --output-dir "$RUN/summary"
```

The first three Python commands save a comparison table and ROC curve under `summary/`. To train the second model and update the review policy for the app, continue with these commands.

```bash
python -m src.train --data-root "$DATA" --mode trimmed --epochs 3 --max-train-samples 0 --max-dev-samples 0 --device cuda --output-dir "$RUN/trimmed" --checkpoint-dir "$CKPT/trimmed"
python -m src.evaluate --data-root "$DATA" --checkpoint "$CKPT/trimmed/best_model.pt" --split eval --max-samples 0 --device cuda --output-dir "$RUN/trimmed/heldout"
python -m src.refine --results-root "$RUN" --output-dir "$RUN/fusion" --skip-placement
```

To view the full data results in the notebook, set `ECHOVERIFY_FULL_RUN` to `results/full_training`. To serve the full data models, point `ECHOVERIFY_RAW_CHECKPOINT` and `ECHOVERIFY_TRIMMED_CHECKPOINT` to the new weights under `checkpoints/full_training/` and `ECHOVERIFY_REVIEW_POLICY` to `results/full_training/fusion/review_policy.json`.

## Optional transcription and review export

`python -m src.transcribe_review` runs the same review predictor as Streamlit and transcribes the recording with a local Whisper model. FFmpeg decodes the transcription input to mono, 16 kHz audio in memory. Screening uses the original recording with the saved model preprocessing, so the benchmark remains comparable.

Install FFmpeg on PATH and run `python -m pip install openai-whisper` in the EchoVerify environment. The first run downloads the selected Whisper model if it is uncached.

```bash
python -m src.transcribe_review recording.wav
```

The command prints a JSON report containing the transcript, audio metadata, and screening result. To save these fields in the `echoverify.reviews` MongoDB collection, install `pymongo>=4.2`, configure `ECHOVERIFY_MONGODB_URI` in your shell, and add `--save`. The MongoDB record contains no audio bytes. Transcripts may still contain sensitive information. Save only recordings you have permission to retain and use an access-controlled database. The Streamlit app continues to provide screening without transcription or a database.

## Project files

- `data/` holds local audio and regenerated data. Repository score exports and manifests under `results/` support the evaluation without redistributing audio.
- `notebooks/` contains the training walkthrough and the benchmark evaluation.
- `src/` contains preprocessing, training, evaluation, and inference.
- `ui/` contains the Streamlit app.
- `results/` contains the baseline and full-training experiment results.
- `docs/` contains the architecture and interface screenshots.

## Known limitations

The score is uncalibrated. Use the tool to prioritize source checks and manual review. Performance comes from the official ASVspoof 2019 LA Eval split. Unfamiliar generators and different audio conditions can change both the score and the outcome. The background placement audit used the archived subset checkpoints, and accent-level fairness was unmeasured. Raw and trimmed views each use up to their first four seconds of audio. The app processes recordings on its host and does not write uploads to disk. Run locally for sensitive audio and upload recordings you have permission to use.

## Contact

Hitika Ghanani, M.S. Applied Data Science, University of Florida. [hghanani@ufl.edu](mailto:hghanani@ufl.edu).
