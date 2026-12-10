"""Build the EchoVerify course report from its verified project evidence."""
from pathlib import Path
from io import BytesIO
from html import unescape
from zipfile import ZipFile, ZIP_DEFLATED
import csv
import json
import os
import re
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image, Paragraph, Spacer, Table, TableStyle
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FULL = ROOT / "results/full_training"
ASSETS = ROOT / "ui/guide_assets"
ARCHIVE = Path.home() / "Downloads/EchoVerify_placement_audit.tar.gz"
PAGE_W, PAGE_H = letter
X_MARGIN, Y_MARGIN, GUTTER = 20 * mm, 19 * mm, 10 * mm
COL = (PAGE_W - 2 * X_MARGIN - GUTTER) / 2
NAVY = "#274761"
TEAL = "#167976"
RUST = "#ad5262"

font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
for name, file in [("TNR", "times.ttf"), ("TNR-B", "timesbd.ttf"), ("TNR-I", "timesi.ttf"), ("TNR-BI", "timesbi.ttf")]:
    pdfmetrics.registerFont(TTFont(name, font_path / file))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")
BODY = ParagraphStyle("body", fontName="TNR", fontSize=10, leading=12.2, alignment=TA_JUSTIFY)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9, leading=10.5, alignment=TA_LEFT)
HEAD = ParagraphStyle("head", parent=BODY, fontName="TNR-B", fontSize=11, leading=13, alignment=TA_CENTER)
SUB = ParagraphStyle("sub", parent=BODY, fontName="TNR-I", fontSize=10, leading=12, alignment=TA_LEFT)
CAP = ParagraphStyle("cap", parent=SMALL, fontSize=9, leading=10.5)
CELL = ParagraphStyle("cell", parent=SMALL, fontSize=8.7, leading=10.3)

def P(text):
    return [Paragraph(text, BODY), Spacer(1, 5)]

def H(text):
    return [Spacer(1, 5), Paragraph(text, HEAD), Spacer(1, 6)]

def S(text):
    return [Spacer(1, 2), Paragraph(text, SUB), Spacer(1, 4)]

def F(path, caption, max_height=165):
    if isinstance(path, BytesIO):
        path.seek(0)
    with PILImage.open(path) as im:
        width, height = im.size
    if isinstance(path, BytesIO):
        path.seek(0)
    scale = min(COL / width, max_height / height)
    image = Image(path, width * scale, height * scale, hAlign="CENTER")
    image.report_source = path
    return [Spacer(1, 5), image,
            Spacer(1, 4), Paragraph(caption, CAP), Spacer(1, 7)]

def T(rows, caption, fractions=None):
    count = len(rows[0])
    widths = [COL * x for x in (fractions or [1/count] * count)]
    formatted = [[Paragraph(("<b>" + str(x) + "</b>") if idx == 0 else str(x), CELL) for x in row]
                 for idx, row in enumerate(rows)]
    table = Table(formatted, colWidths=widths)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return [Spacer(1, 4), Paragraph(caption, CAP), Spacer(1, 4), table, Spacer(1, 8)]

def get_rows(path):
    return list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))

def chart(width=4.55, height=2.4):
    return plt.subplots(figsize=(width, height), layout="constrained")

def figure(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=320, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return buffer

def clean(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#d9dee2", linewidth=0.6)
    axis.set_axisbelow(True)

plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8,
                     "axes.labelsize":8, "legend.fontsize":7.3, "axes.titlesize":9})

def benchmark_roc():
    fig, ax = chart(height=2.65)
    names = [
        ("Subset raw", ROOT / "results/raw/heldout/eval_scores.csv", NAVY),
        ("Full raw", FULL / "raw/heldout/eval_scores.csv", TEAL),
        ("Full trimmed", FULL / "trimmed/heldout/eval_scores.csv", RUST),
    ]
    all_rows = {}
    for name, path, color in names:
        rows = {row["utt_id"]: row for row in get_rows(path)}
        assert len(rows) == 71237
        all_rows[name] = rows
        labels = [int(r["true_label"]) for r in rows.values()]
        fpr, tpr, _ = roc_curve(labels, [float(r["score"]) for r in rows.values()])
        ax.plot(fpr, tpr, label=name, color=color, linewidth=1.4)
    raw, trim = all_rows["Full raw"], all_rows["Full trimmed"]
    assert raw.keys() == trim.keys()
    assert all(raw[k]["true_label"] == trim[k]["true_label"] for k in raw)
    fpr, tpr, _ = roc_curve(
        [int(raw[k]["true_label"]) for k in raw],
        [0.7 * float(raw[k]["logit"]) + 0.3 * float(trim[k]["logit"]) for k in raw],
    )
    ax.plot(fpr, tpr, "--", linewidth=1.5, color="#584275", label="Full fusion")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, .55), ylim=(.4, 1.01))
    clean(ax)
    ax.legend(loc="lower right", frameon=False)
    return figure(fig)

def training_plot():
    fig, axis = chart(height=2.35)
    for model, color in [("raw", TEAL), ("trimmed", RUST)]:
        history = json.loads((FULL / model / "history.json").read_text())
        axis.plot(history["epoch"], 100*np.array(history["dev_eer"]), "o-", color=color, label=model.title())
    axis.set(xlabel="Epoch", ylabel="Development EER (%)", xticks=[1, 2, 3])
    clean(axis)
    axis.legend(frameon=False)
    return figure(fig)

def attack_plot():
    fig, axis = chart(height=2.55)
    rows = [r for r in get_rows(FULL / "fusion/heldout_by_attack.csv") if r["true_label"] == "1"]
    names = [r["attack_id"] for r in rows]
    bottom = np.zeros(len(names))
    for field, label, color in [("low_scores","Low",RUST),("reviews","Review","#cfab57"),("flags","Flagged",TEAL)]:
        vals = np.array([100*int(r[field])/int(r["recordings"]) for r in rows])
        axis.bar(names, vals, bottom=bottom, label=label, color=color, width=.72)
        bottom += vals
    axis.set(ylabel="Share of recordings (%)", ylim=(0,100))
    axis.tick_params(axis="x",rotation=60)
    clean(axis)
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.19))
    return figure(fig)

def audit_csv(filename):
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        raw = archive.extractfile(f"placement_audit/{filename}").read().decode("utf-8-sig")
    return list(csv.DictReader(raw.splitlines()))

def audit_plot():
    fig, axes = plt.subplots(1, 2, figsize=(4.65, 2.65), layout="constrained", sharey=True)
    for axis, rows, measure, title in [
        (axes[0], audit_csv("cnn_summary.csv"), "flip_rate", "Controlled raw CNN"),
        (axes[1], audit_csv("app_summary.csv"), "outcome_change_rate", "Application fusion"),
    ]:
        for label, name, color in [("0","Genuine",TEAL), ("1","Synthetic",RUST)]:
            sub = [r for r in rows if r["label"] == label and r["background_type"] == "recorded_noise"
                   and (measure != "flip_rate" or r["model"] == "full-raw")]
            sub.sort(key=lambda r: float(r["leading_seconds"]))
            axis.plot([float(r["leading_seconds"]) for r in sub], [100*float(r[measure]) for r in sub],
                      marker="o", color=color, label=name)
        axis.set(title=title, xlabel="Leading background (s)", xticks=[.1,.5,.9], ylim=(0,58))
        clean(axis)
    axes[0].set_ylabel("Changes vs. reference (%)")
    axes[1].legend(frameon=False, loc="upper right")
    return figure(fig)

def placement_diagram():
    fig, ax = chart(height=1.85)
    for y, lead in enumerate([.9, .5, .1]):
        ax.barh(y, 4, left=0, color="#d6dce0", height=.48)
        ax.barh(y, 3, left=lead, color=TEAL, height=.48)
        ax.text(lead+1.5, y, "Same speech segment", fontsize=7.5, ha="center", va="center", color="white")
    ax.set(yticks=[0,1,2], yticklabels=["0.9 s","0.5 s (ref.)","0.1 s"], xlim=(0,4),
           xlabel="Position within the four-second input (s)", xticks=[0,1,2,3,4])
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    return figure(fig)

def architecture():
    fig, ax = chart(height=2.72)
    ax.set(xlim=(0,1), ylim=(0,1))
    ax.axis("off")
    for x, y, text, fill in [
        (.5,.94,"Recording → mono audio at 16 kHz","#e8f0f4"),
        (.24,.72,"Raw branch\nPreserve edges","#edf4f3"),
        (.76,.72,"Trimmed branch\nRemove quiet edges","#edf4f3"),
        (.24,.49,"4 s → log-Mel → CNN","#edf4f3"),
        (.76,.49,"4 s → log-Mel → CNN","#edf4f3"),
        (.5,.27,"0.70 raw logit + 0.30 trimmed logit","#e8f0f4"),
        (.5,.06,"Sigmoid → review cutoffs → Streamlit result","#e8f0f4"),
    ]:
        ax.text(x,y,text,ha="center",va="center",fontsize=8.4,
                bbox=dict(boxstyle="round,pad=.36",facecolor=fill,edgecolor="#52717c",linewidth=.65))
    for x in [.24,.76]:
        for start,end in [((.5,.86),(x,.79)),((x,.64),(x,.55)),((x,.42),(.5,.32))]:
            ax.annotate("",xy=end,xytext=start,arrowprops=dict(arrowstyle="->",color=NAVY,lw=.8))
    ax.annotate("",xy=(.5,.12),xytext=(.5,.20),arrowprops=dict(arrowstyle="->",color=NAVY,lw=.8))
    return figure(fig)

def page_number(c, number):
    c.setFont("TNR", 8.3)
    c.setFillColor(colors.HexColor("#505050"))
    c.drawCentredString(PAGE_W/2, 11 * mm, str(number))
    c.setFillColor(colors.black)

def draw_column(c, x, top, items):
    y = top
    for item in items:
        width, height = item.wrap(COL, max(y - Y_MARGIN, 1))
        if y-height < Y_MARGIN:
            raise ValueError(f"Page {c.getPageNumber()}, column at x={x:.0f} overflows by {Y_MARGIN-y+height:.1f} pt")
        item.drawOn(c, x, y-height, _sW=COL-width)
        y -= height
    return round(y-Y_MARGIN, 1)

def title(c):
    style = ParagraphStyle("title", fontName="TNR", fontSize=24, leading=27, alignment=TA_CENTER)
    author = ParagraphStyle("author", fontName="TNR", fontSize=11, leading=13, alignment=TA_CENTER)
    y = PAGE_H-Y_MARGIN
    for value, appearance, gap in [
        ("EchoVerify: Audio Deepfake Screening and Background Placement Sensitivity", style, 12),
        ("Hitika Ghanani<br/>M.S. Applied Data Science, University of Florida<br/>Gainesville, Florida · hghanani@ufl.edu", author, 17),
    ]:
        p = Paragraph(value, appearance)
        _, height = p.wrap(PAGE_W-2*X_MARGIN, y)
        p.drawOn(c, X_MARGIN, y-height)
        y -= height+gap
    return y

def render(pages):
    file = OUT / "EchoVerify_Final_Report.pdf"
    c = Canvas(str(file), pagesize=letter)
    c.setTitle("EchoVerify: Audio Deepfake Screening and Background Placement Sensitivity")
    c.setAuthor("Hitika Ghanani")
    c.setSubject("Applied Machine Learning II semester project report")
    for number, (left,right) in enumerate(pages, start=1):
        top = title(c) if number==1 else PAGE_H-Y_MARGIN
        left_space = draw_column(c, X_MARGIN, top, left)
        right_space = draw_column(c, X_MARGIN+COL+GUTTER, top, right)
        print(f"Page {number:02}: remaining {left_space:.1f}, {right_space:.1f} pt")
        page_number(c, number)
        c.showPage()
    c.save()
    print(file)

def first_half():
    return [
        (
            P("<b>Abstract</b>  EchoVerify screens short recordings for synthetic speech and tests whether the position of unchanged speech can alter that screening result. Two convolutional neural networks process raw and edge-trimmed views of a 16 kHz recording. A fixed logit blend produces a score and a three-outcome review policy. Training the raw network on all 25,380 ASVspoof 2019 Logical Access training recordings improved equal error rate from 12.26% to 7.48% on the same 71,237 evaluation clips. The full-training fusion raised ROC-AUC to 0.9675 and referred 24.36% of the evaluation set for review. A paired audit evaluated 1,200 variants of 200 recordings at three speech positions under zero and recorded backgrounds. With recorded background, moving from 0.5 to 0.1 seconds of leading background changed the application's outcome for 41% of bona fide and 51% of spoof recordings in the audit. A local integration test also verified transcription and database read-back. These results support using the application to prioritize follow-up while exposing a measurable dependence on how speech is placed in the input window.")
            + P("<b>Index Terms</b>  audio deepfake detection, speech spoofing, shortcut learning, abstention, robustness evaluation.")
            + H("I. INTRODUCTION")
            + P("A short voice message can carry a convincing request in a familiar voice. When the source is uncertain, the person receiving it may need to decide whether to seek independent confirmation. The Federal Trade Commission's voice cloning challenge identifies fraud and related consumer harms as reasons for exploring multiple forms of intervention [1]. EchoVerify addresses one place in that workflow. It screens a recording, explains how the score led to an outcome, and gives the reviewer a way to inspect what the model received.")
            + P("The project targets synthetic and converted speech in the Logical Access setting. Its empirical claim is tied to ASVspoof 2019 and a controlled placement audit. The intended product is a research screening prototype for short clips.")
        ,
            S("A. Research questions and contributions")
            + P("<b>RQ1.</b> How does full-data training change the raw detector's ranking and fixed-threshold errors on the official, held-out evaluation split? The baseline and full-training experiments provide predictions for the same 71,237 utterance identifiers. This makes differences in errors interpretable on a matched test cohort.")
            + P("<b>RQ2.</b> How does an edge-trimmed view affect the evaluation and the final review policy? EchoVerify trains a second model with the same network family, compares the two views, and selects a logit blend on development data. Fixed binary decisions and three-outcome application decisions are measured separately.")
            + P("<b>RQ3.</b> Does moving the speech within the input window change a decision when the speech samples are held fixed? The audit uses a paired design under two backgrounds and tests the direct model path alongside the preprocessing used by the application.")
            + P("The work contributes an end-to-end prototype, a matched full-cohort benchmark, a review policy with an explicit referral outcome, and an audit that connects the model's behavior to the way recordings actually enter the application. The paired audit makes a specific input dependency visible even when aggregate benchmark performance improves.")
            + S("B. Organization")
            + P("Section II situates the work in prior anti-spoofing, shortcut learning, and selective prediction research. Section III describes data. Sections IV and V explain the system and evaluation. Sections VI and VII report benchmark and placement results. Section VIII covers the interface and verification. Sections IX and X discuss risks, future work, and conclusions.")
        ),
        (
            H("II. RELATED WORK")
            + S("A. Speech spoofing benchmarks and models")
            + P("ASVspoof 2019 separates logical access, which includes synthesized and voice-converted utterances, from physical access, which examines playback or replay [2], [3]. Its official partitions give a shared test protocol and expose detectors to evaluation attack systems outside the training attack identifiers. The test distribution also makes aggregate accuracy sensitive to class prevalence. EchoVerify therefore reports ranking and class-specific errors alongside accuracy.")
            + P("AASIST applies graph attention across spectral and temporal dimensions [4]. Other systems use a self-supervised wav2vec 2.0 front end and augmentation to improve spoof and deepfake detection [5]. Those architectures are relevant baselines for a subsequent matched comparison. EchoVerify uses a compact log-Mel CNN to make changes in preprocessing easier to trace through the pipeline and to make local inference practical.")
            + S("B. Shortcut learning and external validity")
            + P("A shortcut is a feature that works well in the training environment but fails when the conditions change [6]. M\u00fcller <i>et al.</i> identify edge silence as an artifact in ASVspoof recordings [7]. Their work motivates an intervention that keeps speech fixed while changing its placement. EchoVerify measures the effect both before and after the application's preprocessing, since trimming, cropping, and padding may change how a waveform is ultimately seen by the CNN.")
            + P("The performance of audio deepfake detectors can change substantially on found recordings [8]. The official Logical Access evaluation is valuable as a reproducible benchmark. Its metric values apply to the supplied recording and attack population. The placement audit probes one additional axis of variation and supports narrower, condition-specific claims.")
            + S("C. Selective prediction")
            + P("Selective classifiers can defer decisions, creating a trade-off between coverage and risk [9]. EchoVerify borrows the idea of deferral and applies a simple empirical score interval. The application exposes the interval and its outcome so a user can distinguish a referral from a higher-scoring flag. Evaluation measures referral volume as well as errors at the remaining outcomes.")
        ,
            H("III. DATA AND EXPERIMENTAL SCOPE")
            + P("The full models use the official ASVspoof 2019 Logical Access Train and Development partitions. The earlier raw baseline used a seeded stratified subset of 2,000 training and 1,000 development recordings. The official evaluation cohort remains the same for the baseline and full-training comparisons. This arrangement measures the combined effect of training on more data and selecting a threshold with the larger development partition.")
            + T([["Partition","Bona fide","Spoof","Total"],["Train","2,580","22,800","25,380"],["Dev","2,548","22,296","24,844"],["Eval","7,355","63,882","71,237"]],
                "<b>TABLE I.</b> OFFICIAL LOGICAL ACCESS COUNTS", [.28,.24,.24,.24])
            + P("The spoof class is approximately 89.7% of the evaluation set. A rule that flags every recording consequently attains about 89.7% accuracy while falsely flagging every bona fide recording. The project interprets each accuracy alongside the false-flag rate on bona fide clips, the miss rate on spoof clips, and threshold-independent ranking. The benchmark prevalence should also be kept in mind when interpreting the application referral rate.")
            + P("Train and development include attack types A01 through A06. The official held-out evaluation contains spoof attacks A07 through A19, with 4,914 recordings per spoof attack. The protocol label specifies bona fide or spoof. It does not supply a user-facing guarantee about speaker identity or provenance.")
            + S("A. Separation of development and evaluation")
            + P("Development data supports model and policy selection. The official evaluation set is used to measure the selected models, not to set the deployed thresholds. The placement study draws a separate balanced sample from Eval and obtains background donors from the bona fide training partition. Its 100 recordings per class are eligible clips for a particular controlled construction, not a random estimate of all Eval conditions.")
            + P("Benchmark predictions are joined by utterance ID across models. The audit joins modified waveforms back to their reference by utterance and background. These joins support paired comparisons and prevent differences in clip composition from being read as differences in model behavior.")
        ),
        (
            H("IV. SYSTEM DESIGN AND IMPLEMENTATION")
            + S("A. End-to-end architecture")
            + P("A recording is decoded and converted to mono when needed, resampled to 16 kHz, and processed through two branches. The raw branch preserves the original leading and trailing audio before fixed-length conversion. The trimmed branch removes low-energy edges using a 30 dB threshold before the same four-second conversion. Long inputs use the first four seconds of the branch's processed audio. Short inputs are zero-padded to 64,000 samples.")
            + F(architecture(), "<b>Fig. 1.</b> Production screening path. The two branches use the same CNN architecture with separately trained parameters. The review policy acts on one fused score.", 191)
            + P("The preprocessing configuration is stored with each checkpoint. During inference, the predictor restores the settings before constructing each model input. The raw and trimmed charts are generated from the respective processed arrays and their model features. This matters for a longer recording because the plotted input, the original playback, and the number of seconds submitted can describe different portions of the same file.")
            + S("B. Feature representation")
            + P("Each branch computes a 64-band log-Mel spectrogram with a 512-sample FFT and a 160-sample hop. At 16 kHz these correspond to approximately 32 and 10 milliseconds. The representation summarizes time-varying frequency energy and exposes localized structure to two-dimensional convolution. The plots are model-input diagnostics and do not identify which waveform features drove a decision.")
        ,
            S("C. CNN design")
            + P("Four convolutional blocks expand the channel dimension from one to 16, 32, 64, and 128. Each block uses a 3 by 3 convolution, batch normalization, ReLU, and max pooling. Adaptive average pooling produces a 2 by 2 feature map per channel. A 64-unit dense layer and dropout precede a single output logit. This is a binary discriminative model. It classifies a fixed acoustic window and does not reconstruct or identify the source speaker.")
            + P("Using the same model family for both branches keeps the comparison focused on differences in the inputs and the resulting learned parameters. Trimming still changes several coupled input properties, including how much speech survives first-window cropping and where zero padding appears. The experiments therefore evaluate the full effect of the preprocessing choice.")
            + S("D. Fusion and serving")
            + P("The final classifier combines raw and trimmed logits with weights of 0.70 and 0.30. A sigmoid converts the combined logit into a score between zero and one. A separate review policy maps the score to one of three outcomes. The app discloses the review interval and the binary benchmark cutoff separately.")
            + T([["Component","Role"],["Preprocessing and features","Mono conversion, 16 kHz, edge handling, four-second inputs, log-Mel transforms"],["Per-branch CNN","Raw and trimmed model logits"],["Review policy","Weighted logit fusion, score, and referral logic"],["Streamlit interface","Upload, playback, screening result, and input plots"],["Optional review command","FFmpeg standardization, Whisper transcript, and optional MongoDB save"]],
                "<b>TABLE II.</b> PIPELINE COMPONENTS", [.34,.66])
            + P("The interface uses a cached predictor that reloads when configured artifact revisions change. The CLI adds a transcription path for local review. That extension processes a standardized audio copy for transcription, while the detector continues to use its checkpoint-specific preprocessing on the original recording.")
        ),
        (
            H("V. TRAINING AND EVALUATION PROTOCOL")
            + S("A. Model training")
            + P("The full models were trained on UF HiPerGator using a CUDA-enabled NVIDIA L4. Both configurations ran for three epochs using seed 42, batch size 32, and an initial Adam learning rate of 0.001. The objective was weighted binary cross-entropy with logits. Spoof was the positive label and its positive weight was the ratio of bona fide to spoof counts in the training cohort, approximately 0.1132. The weighting reduces the influence of the majority positive class on the objective.")
            + T([["Setting","Value"],["Partitions","Official Train and Dev"],["Epochs / batch size","3 / 32"],["Optimizer","Adam, initial learning rate 0.001"],["Run seed","42"],["Checkpoint selection","Minimum development EER"],["Best epoch, raw / trimmed","3 / 1"]],
                "<b>TABLE III.</b> FULL TRAINING SETTINGS", [.49,.51])
            + F(training_plot(), "<b>Fig. 2.</b> Development EER by epoch. The raw and trimmed models reached their best recorded development EER at epochs three and one, respectively.", 150)
            + P("The raw run reached about 0.78% development EER. The trimmed run reached 11.03% at its first epoch and then deteriorated on development despite continued training-loss improvement. The minimum-EER selection retained the first trimmed checkpoint. The test cohort supplies the comparison used to judge generalization.")
        ,
            S("B. Thresholds and selection")
            + P("Individual CNNs save a development operating cutoff near the equal-error point. At final evaluation a score equal to or above the cutoff is predicted as spoof. The binary results therefore correspond to a specific development-selected policy whose false-flag and miss rates can differ on Eval. Evaluation-set EER is separately calculated from the full test score distribution.")
            + P("Fusion candidates included raw scoring, constrained weighted logit mixtures, and a class-weighted fitted logistic combination. Speaker-separated subsets of development support selection and policy estimation. The selected 70/30 blend used validation ranking on 5,032 development recordings. Base checkpoints had already been selected on official development data, so this selection remains part of the development lifecycle. Eval is the held-out assessment.")
            + S("C. Evaluation measures")
            + P("<b>ROC-AUC</b> measures ranking across cutoffs. <b>EER</b> estimates the point at which the false-positive and false-negative rates are equal. <b>F1</b> is the harmonic mean of precision and recall for spoof. At the saved binary cutoff, the bona fide false-positive rate divides the number of false flags by the number of bona fide recordings. The spoof false-negative rate divides misses by the number of spoof recordings.")
            + P("For the three-outcome policy, the referral rate includes all test recordings assigned to review. The decisive bona fide flag rate uses the bona fide count, and the decisive spoof low-score rate uses the spoof count. A referral is not counted as a successful detection or a decisive error. Its cost appears separately in the workload figures.")
            + P("The benchmark and intervention answer different questions. Eval measures how scores discriminate over the recorded holdout distribution. Placement compares paired outcomes with fixed linguistic material and fixed-length inputs. A deployment can show a better held-out ranking while remaining sensitive to these controlled changes.")
        ),
        (
            H("VI. HELD-OUT BENCHMARK RESULTS")
            + S("A. Matched comparison across models")
            + T([["Model","AUC","EER","Accuracy"],["Subset raw","0.9423","12.26%","84.37%"],["Full raw","0.9622","7.48%","88.27%"],["Full trimmed","0.8664","20.71%","72.40%"],["Full fusion","0.9675","7.33%","83.35%"]],
                 "<b>TABLE IV.</b> RANKING AND BINARY ACCURACY ON EVAL", [.32,.22,.23,.23])
            + F(benchmark_roc(), "<b>Fig. 3.</b> ROC curves recomputed from saved Eval predictions. Axes show the low-to-moderate false-positive region. Table IV reports full-curve AUC.", 164)
            + P("Full training improved the raw baseline by 0.0199 ROC-AUC and 4.78 percentage points of EER. At the fixed development cutoffs, raw-model spoof F1 increased from 0.9052 to 0.9301. The earlier cutoff was 0.4371 and the full-training cutoff was 0.8068. The numerical cutoffs describe model-specific score scales.")
            + P("The full trimmed branch had weaker standalone ranking than either raw model. Its performance is compatible with losing benchmark cues, changing the amount or placement of speech presented to the model, or both. The experiment captures the joint consequences of training and evaluating with the trimmed representation.")
        ,
            S("B. Fixed binary operating points")
            + T([["Model","FP","FN","FP rate","FN rate"],["Subset raw","384","10,750","5.22%","16.83%"],["Full raw","39","8,315","0.53%","13.02%"],["Full fusion","19","11,845","0.26%","18.54%"]],
                 "<b>TABLE V.</b> BINARY ERRORS AT SAVED CUTOFFS", [.26,.12,.20,.21,.21])
            + P("The raw baseline correctly accepted 6,971 bona fide recordings and detected 53,132 spoofs. Full training increased those counts to 7,316 and 55,567, respectively. On the same test population, the larger raw model made 345 fewer bona fide false flags and 2,435 fewer spoof misses.")
            + P("Full fusion gave the best ROC-AUC and EER in Table IV. At its saved binary cutoff of 0.8438, fusion produced 19 bona fide false flags and 11,845 spoof misses, compared with 39 and 8,315 for the full raw model. The higher aggregate ranking coexisted with a more conservative binary operating point. A deployment that values fewer false flags will weigh that trade differently from one that prioritizes detecting more spoofs.")
            + S("C. Implications of prevalence")
            + P("A comparison at one cutoff is sensitive to the errors each decision maker is trying to avoid. In Eq. (1), expected false flags scale with the fraction of genuine inputs. Expected misses scale with the fraction of spoof inputs. The reported evaluation proportions and error rates therefore need context when used to estimate a practical workload.")
            + P("<b>(1)</b>  Errors per input = (genuine share × false-positive rate) + (spoof share × false-negative rate).")
            + P("The app uses two review cutoffs so intermediate scores can be sent for review. That policy has its own class-conditional outcomes, reported next. Table V applies only to the binary benchmark rule.")
        ),
    ]

def references():
    entries = [
        ("Federal Trade Commission, “FTC announces exploratory challenge to prevent the harms of AI-enabled voice cloning,” Nov. 2023.",
         "https://www.ftc.gov/news-events/news/press-releases/2023/11/ftc-announces-exploratory-challenge-prevent-harms-ai-enabled-voice-cloning", "FTC press release"),
        ("M. Todisco <i>et al.</i>, “ASVspoof 2019: Future horizons in spoofed and fake audio detection,” in <i>Proc. Interspeech</i>, 2019, pp. 1008–1012.",
         "https://doi.org/10.21437/Interspeech.2019-2249", "doi:10.21437/Interspeech.2019-2249"),
        ("X. Wang <i>et al.</i>, “ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech,” <i>Comput. Speech Lang.</i>, vol. 64, Art. no. 101114, 2020.",
         "https://doi.org/10.1016/j.csl.2020.101114", "doi:10.1016/j.csl.2020.101114"),
        ("J.-W. Jung <i>et al.</i>, “AASIST: Audio anti-spoofing using integrated spectro-temporal graph attention networks,” in <i>Proc. ICASSP</i>, 2022, pp. 6367–6371.",
         "https://doi.org/10.1109/ICASSP43922.2022.9747766", "IEEE Xplore"),
        ("H. Tak <i>et al.</i>, “Automatic speaker verification spoofing and deepfake detection using Wav2vec 2.0 and data augmentation,” in <i>Proc. Odyssey</i>, 2022.",
         "https://www.isca-archive.org/odyssey_2022/tak22_odyssey.html", "ISCA Archive"),
        ("R. Geirhos <i>et al.</i>, “Shortcut learning in deep neural networks,” <i>Nat. Mach. Intell.</i>, vol. 2, pp. 665–673, 2020.",
         "https://doi.org/10.1038/s42256-020-00257-z", "doi:10.1038/s42256-020-00257-z"),
        ("N. M. Müller <i>et al.</i>, “Speech is silver, silence is golden: What do ASVspoof-trained models really learn?” in <i>Proc. ASVspoof Workshop</i>, 2021.",
         "https://www.isca-archive.org/asvspoof_2021/muller21_asvspoof.html", "ISCA Archive"),
        ("N. M. Müller <i>et al.</i>, “Does audio deepfake detection generalize?” in <i>Proc. Interspeech</i>, 2022.",
         "https://www.isca-archive.org/interspeech_2022/muller22_interspeech.html", "ISCA Archive"),
        ("Y. Geifman and R. El-Yaniv, “Selective classification for deep neural networks,” in <i>Adv. Neural Inf. Process. Syst.</i>, vol. 30, 2017.",
         "https://arxiv.org/abs/1705.08500", "arXiv:1705.08500"),
        ("A. Radford <i>et al.</i>, “Robust speech recognition via large-scale weak supervision,” in <i>Proc. ICML</i>, 2023, pp. 28492–28518.",
         "https://proceedings.mlr.press/v202/radford23a.html", "PMLR"),
        ("MongoDB, “Install MongoDB Community with Docker,” <i>MongoDB Manual</i>, ver. 8.0.",
         "https://www.mongodb.com/docs/v8.0/tutorial/install-mongodb-community-with-docker/", "MongoDB Docs"),
        ("E. Tabassi, <i>Artificial Intelligence Risk Management Framework (AI RMF 1.0)</i>, NIST AI 100-1, Jan. 2023.",
         "https://doi.org/10.6028/NIST.AI.100-1", "doi:10.6028/NIST.AI.100-1"),
    ]
    result = []
    for number, (citation, url, label) in enumerate(entries, start=1):
        result += [Paragraph(f'[{number}] {citation} <link href="{url}">{label}</link>.', SMALL), Spacer(1, 4)]
    return result

def second_half():
    return [
        (
            S("D. Three-outcome review policy")
            + P("The application uses the full fusion lower cutoff of 0.4182 and upper cutoff of 0.9777. Scores below the lower cutoff receive <i>Low synthetic score</i>. Scores from the lower cutoff up to but excluding the upper cutoff receive <i>Needs review</i>. Scores at or above the upper cutoff receive <i>Synthetic cues flagged</i>. The cutoffs were estimated from development scores using 5% class-specific targets. On Eval, achieved rates vary with the new attacks.")
            + T([["Reference class","Low score","Review","Flagged"],
                 ["Bona fide","7,226","124","5"],["Spoof","6,221","17,227","40,434"],["Total","13,447","17,351","40,439"]],
                "<b>TABLE VI.</b> FULL FUSION REVIEW COUNTS", [.33,.23,.22,.22])
            + P("The app referred 17,351 of 71,237 recordings, or 24.36%, and assigned decisive outcomes to the remaining 75.64%. The bona fide flag rate under this policy was 5 of 7,355 (0.068%). The spoof low-score rate was 6,221 of 63,882 (9.74%). Reviews included 1.69% of genuine and 26.97% of spoof recordings. Review requires a separate check by the user.")
            + P("Applying an independently selected review policy to full raw scores referred 14,861 recordings (20.86%). Relative to that policy, fusion referred 2,490 more clips, reduced decisive bona fide flags from six to five, and increased decisive spoof low scores from 5,998 to 6,221. These are comparisons between specific development-selected policies. Fusion's improved score ranking does not itself determine a preferable referral policy.")
            + T([["Policy","Referred","Genuine flags","Spoof low"],["Raw review","14,861","6","5,998"],["Fusion review","17,351","5","6,221"]],
                "<b>TABLE VII.</b> COMPARISON OF DEVELOPMENT-SELECTED REVIEW RULES.", [.29,.22,.25,.24])
            + P("The operating point should fit the review capacity and downstream use. For a queue where a missed spoof is costly, a low spoof miss rate matters. For a queue where an accusation would harm a genuine speaker, a low false-flag rate matters. Publishing the three outcome counts allows both cases to be considered.")
        ,
            S("E. Results by evaluation attack")
            + F(attack_plot(), "<b>Fig. 4.</b> Distribution of full-fusion application outcomes for the 13 spoof attack IDs. Each per-attack denominator is 4,914 recordings.", 178)
            + P("Variation across attack types is substantial. A09 contributes 4,914 flags and zero referrals or low scores under the review policy. A17 contributes only 15 flags, 92 reviews, and 4,807 low scores. This one attack accounts for about 77.3% of all 6,221 spoof low scores. The full raw model also struggled with A17, flagging 64 of 4,914 recordings at its binary cutoff.")
            + P("Referral can hide an important part of the pattern if only the pooled low-score rate is presented. A13 contributes 3,232 referrals and A18 contributes 3,138. In contrast, A17 is overwhelmingly assigned to the low category. A second review route would benefit users who encounter the former categories, while the latter result illustrates cases in which the policy is decisively wrong.")
            + S("F. Interpreting the operating results")
            + P("The fixed operating results show two distinct changes. Training the raw CNN on the full partition improved both its observed fixed-threshold class errors. The fused policy changed which inputs it flagged, missed, or deferred. The benchmark therefore supports retaining the full raw model as a reference while explaining the additional cost and benefits of the app policy.")
            + P("All three-way counts use the official Eval split. A deployment with more genuine clips, different generators, or different audio conditions would require its own measurement of workload and error rates.")
        ),
        (
            H("VII. BACKGROUND PLACEMENT AUDIT")
            + S("A. Controlled intervention")
            + P("The placement audit changes the position of an extracted speech segment inside a four-second window. It is a paired intervention. The same selected speech samples are reused at each position, so outcome changes can be attributed to the configured input change within the experiment.")
            + P("Eligibility was based on a usable three-second segment after low-energy edge detection. The seeded selection balanced 100 bona fide and 100 spoof Eval recordings. For each recording, the construction adds one second of total background, distributed as 0.1, 0.5, or 0.9 seconds before the speech and the remainder after it. Consequently, each condition has the same total duration and speech payload.")
            + F(placement_diagram(), "<b>Fig. 5.</b> Schematic of the paired construction. Shaded edges show background allocation. The 0.5 s placement is the within-background reference.", 132)
            + P("Two backgrounds were used. The first is zeros. The second is recorded background collected from five bona fide training donors and scaled to −50 dBFS. Donor assignment was deterministic. The design creates six variants per recording and 1,200 variants total. Each reference comparison pairs an off-center variant with the centered variant of the same utterance under the same background.")
            + P("The audit is not a broad noise stress test. The edge recording is quiet, ends at the speech boundaries, and comes from a small donor pool. The results describe this pairing and construction rather than all acoustically plausible interventions.")
        ,
            S("B. Controlled model and application conditions")
            + T([["Condition","Input path","Main outcome"],["Direct CNN","Constructed input, bypass edge trimming","Binary decision"],["Direct fusion","Both CNNs score the constructed input","Binary and three-way outcomes"],["Application","WAV upload decoded and preprocessed by the review predictor","Binary and three-way outcomes"]],
                "<b>TABLE VIII.</b> AUDIT SCORING PATHS", [.24,.43,.33])
            + P("In the controlled-input condition, the subset raw, full raw, and full trimmed CNNs receive constructed fixed-length waveforms without a second trimming step. Their predictions use the saved binary threshold for each model. This isolates the response to the modeled placement while holding the supplied speech samples constant.")
            + P("In the controlled fusion condition, the saved fusion policy operates on logits from the two full CNNs evaluated on the constructed input. In the application condition, the same constructed variant is encoded as WAV and processed by the review predictor used by Streamlit. The two branches then follow their own stored preprocessing. Differences between the two fusion paths reflect the behavior of the full input pipeline.")
            + S("C. Outcomes and denominators")
            + P("A binary flip means the prediction crossed the saved binary cutoff relative to the centered reference. An application outcome change means any change among Low, Review, and Flagged. A flag change means entering or leaving Flagged. The same variant can cross a binary cutoff without changing its three-outcome label, or enter review without becoming flagged.")
            + P("For each class and nonreference position there are 100 paired comparisons. Percentages are computed separately by background and class. The centered comparison has a zero change rate by construction. No variants were rejected by the application during this run.")
        ),
        (
            S("D. Paired results")
            + T([["Background / lead","Raw subset G/S","Raw full G/S","App G/S"],
                 ["Recorded / 0.1 s","34 / 20","32 / 35","41 / 51"],
                 ["Recorded / 0.9 s","14 / 11","0 / 17","3 / 18"],
                 ["Zeros / 0.1 s","3 / 0","6 / 2","9 / 5"],
                 ["Zeros / 0.9 s","5 / 0","3 / 0","14 / 12"]],
                "<b>TABLE IX.</b> CHANGES PER 100 PAIRED RECORDINGS. G/S = GENUINE/SPOOF.", [.34,.22,.23,.21])
            + F(audit_plot(), "<b>Fig. 6.</b> Recorded-background placement results. Left uses the full raw CNN's binary decision. Right uses any change in the application's three-outcome policy.", 179)
            + P("Full training did not make the controlled raw model uniformly less sensitive. For recorded background at 0.1 s, the bona fide flip rate fell from 34% to 32%, while the spoof flip rate rose from 20% to 35%. At 0.9 s, bona fide flips fell from 14% to zero, while spoof flips rose from 11% to 17%. The direction of the observed change depends on which class and position are examined.")
            + P("The application was most sensitive in the early speech condition with recorded background. The same shift with zeros caused only 9% and 5% of outcomes to change for bona fide and spoof recordings, respectively. These differences indicate that the influence of position depends on the background used in the intervention.")
        ,
            S("E. What moved in the application")
            + P("At 0.1 seconds of leading recorded background, 41 of 100 bona fide outcomes changed. Thirty-seven moved from Low to Review. Four became Flagged, including two originally in Review and two originally in Low. The increase in review matters operationally even when a clip does not cross the upper cutoff.")
            + P("Of the 51 changed spoof outcomes in the same condition, 28 moved from Low to Review, 22 from Review to Flagged, and one from Low to Flagged. The intervention improved the apparent disposition of those particular spoof variants, while also generating additional referrals and flags for genuine clips. Because its effect differs by class and context, changing the placement is not established as a correction for new recordings.")
            + P("The corresponding controlled-fusion outcome changes were 41% and 51%, matching the application totals for that position and background. At 0.9 seconds, the controlled rates were 4% and 19%, and the application rates were 3% and 18%. The similar totals show the intervention remained visible after application preprocessing. Matching totals do not imply that every individual decision matched across paths.")
            + S("F. Strength and limits of the evidence")
            + P("The fixed speech samples and paired reference support an interpretation within the audio construction. Placement shifts also affect timing relative to pooling, padding, and the analysis window. The experiment therefore identifies behavioral sensitivity to placement and background rather than a single learned internal feature. Results at multiple positions for the same clip are correlated.")
            + P("The balanced audit helps compare classes directly, but its referral proportion should not be projected onto the imbalanced official benchmark or into a real screening queue. Eligibility, donor reuse, and attack composition constrain generalization. Speaker- or utterance-clustered intervals in a larger audit would help quantify uncertainty without treating the 1,200 variants as independent original recordings.")
        ),
        (
            H("VIII. INTERFACE AND VERIFICATION")
            + S("A. Human–computer interaction")
            + P("The user opens the analysis workspace from the landing page, uploads a recording up to 25 MB and 60 seconds, and can listen before selecting Analyze recording. The result card presents the outcome first, followed by the score and a short plain-language interpretation. An expandable panel explains the thresholds. The guide links the interface controls to the review task and shows annotated screenshots.")
            + F(ASSETS/"upload.png", "<b>Fig. 7.</b> Local analysis screen before submission. The user uploads the recording on the left and receives a screening result on the right.", 115)
            + F(ASSETS/"result.png", "<b>Fig. 8.</b> Local review example with a score of 0.6467. The visual capture is a separate audit variant from the 0.6765 integration test.", 115)
            + F(ASSETS/"details.png", "<b>Fig. 9.</b> The waveform view marks the four-second analysis window. Its selectors change the chart and the inspected model input.", 124)
            + P("Audio details expose Waveform and Spectrogram, with selectors for Raw and Trimmed input. The interface resets the previous analysis when the upload changes. The visual views are intended to help users inspect the inputs and recognize conditions such as a long quiet edge before speaking.")
        ,
            S("B. Verification evidence")
            + T([["Test","Observed result"],["Regression suite","13 checks passed; process exit code 0"],["Audit integration","Application predictor and direct reference consistent for checked fixtures"],["Local interface","Streamlit tests covered outcomes, invalid input, and chart selection. Running landing page inspected in Edge."],["FFmpeg and Whisper","4 s clip, 16 kHz, non-empty English transcript using Whisper base"],["MongoDB read-back","Exact saved ID returned audio metadata, transcript and result. No raw audio bytes."]],
                "<b>TABLE X.</b> LOCAL VERIFICATION SUMMARY", [.33,.67])
            + P("The optional transcription command was tested on the recorded-background spoof variant with 0.5 seconds of leading background. FFmpeg decoded its 256,080 input bytes into four seconds of 16 kHz mono audio. Whisper <i>base</i> produced an English transcript [10]. The review predictor returned Needs review at 0.6765. An exact-ID read-back from MongoDB confirmed the expected fields [11]. This is a single verified integration run, with no transcription accuracy benchmark.")
            + S("C. Demonstration and reproducibility")
            + P("The local demo can present all three outcomes with archived examples. Two of the synthetic examples reuse the same speech under the same background type. One received Needs review at 0.6765 and the other was flagged at approximately 0.9853 when the speech began earlier.")
            + P('Repository: <link href="https://github.com/HitikaGhanani/EchoVerify">github.com/HitikaGhanani/EchoVerify</link>. The local prototype is demonstrated using the full-training checkpoints and matching policy. A shareable hosted URL and a recorded demo link were pending at the time of writing.')
        ),
        (
            H("IX. RESPONSIBLE USE AND FUTURE WORK")
            + S("A. Responsible AI")
            + P("False flags can mislead a reviewer about a genuine speaker. Low scores on synthetic speech can also produce unwarranted trust. EchoVerify describes its outcomes as screening guidance and prompts users to corroborate the source. The intermediate review state gives the system a way to defer. Its evaluation measures the referrals explicitly, consistent with a risk-management approach that considers affected users and downstream decisions [12].")
            + P("The app processes uploaded audio in memory. The local CLI can store transcription text and metadata when the user opts to save. The verified MongoDB record did not contain the source audio bytes. A transcript can still contain sensitive information. A hosted review deployment would need defined access, retention, consent, and deletion procedures appropriate to its users.")
            + P("The benchmark does not provide evidence of parity across accents, languages, recording devices, or channels. Audit evidence also comes from one balanced subset and a small donor pool. EchoVerify is appropriate for exploratory triage with independent verification.")
            + S("B. Future work")
            + P("A follow-up study should expand the placement experiment across speakers, attack IDs, background levels, codecs, and devices. More varied data would permit subgroup reporting and paired uncertainty estimates. Evaluation on real-world or newer generator corpora should be accompanied by calibration and risk–coverage analysis at several review policies.")
            + P("A deployment study should verify a hosted app on representative devices and evaluate whether users understand that a low score is limited evidence. Review workload, false flags, and downstream verification decisions should be tracked together.")
            + H("X. CONCLUSION")
            + P("Full training reduced the raw CNN's EER from 12.26% to 7.48% on the same evaluation set. Fusion reached 7.33% EER and referred 24.36% of recordings under its separate application policy. The paired audit showed that moving unchanged speech within the window can still change the result. EchoVerify makes that difference inspectable and illustrates how benchmark performance, deployed behavior, and human follow-up fit into the same evaluation lifecycle.")
        ,
            H("REFERENCES") + references()
        ),
    ]

def latex_text(value):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "→": r"\(\to\)", "−": r"\(-\)", "×": r"\(\times\)", "·": r"\textperiodcentered{}",
    }
    link = re.compile(r'<link href="([^"]+)">(.*?)</link>')
    parts = []
    end = 0

    def body(item):
        tags = {"<b>": r"\textbf{", "</b>": "}", "<i>": r"\textit{", "</i>": "}", "<br/>": r"\\"}
        return "".join(tags.get(token, "".join(replacements.get(ch,ch) for ch in unescape(token)))
                       for token in re.split(r"(<b>|</b>|<i>|</i>|<br/>)", item))

    for match in link.finditer(value):
        parts.extend([body(value[end:match.start()]), r"\href{" + match[1] + "}{" + body(match[2]) + "}"])
        end = match.end()
    parts.append(body(value[end:]))
    return "".join(parts)

def export_ieee_source(pages):
    preamble = r"""\documentclass[conference,10pt]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{newtxtext}
\usepackage[letterpaper,top=19mm,bottom=19mm,left=20mm,right=20mm]{geometry}
\usepackage{graphicx,array,hyperref}
\setlength{\columnsep}{10mm}
\setlength{\arrayrulewidth}{1pt}
\title{EchoVerify: Audio Deepfake Screening and Background Placement Sensitivity}
\author{\IEEEauthorblockN{Hitika Ghanani}
\IEEEauthorblockA{M.S. Applied Data Science, University of Florida\\
Gainesville, Florida\\ hghanani@ufl.edu}}
\begin{document}
\maketitle
"""
    sections = [preamble]
    image_number = 0
    with ZipFile(OUT / "EchoVerify_IEEE_LaTeX_Source.zip", "w", ZIP_DEFLATED) as package:
        for column_number, column in enumerate((c for pair in pages for c in pair), start=1):
            for item in column:
                if isinstance(item, Paragraph):
                    value = item.text
                    if value.startswith("<b>Abstract</b>  "):
                        sections.append(r"\begin{abstract}" + latex_text(value.split("  ",1)[1]) + r"\end{abstract}")
                    elif value.startswith("<b>Index Terms</b>  "):
                        sections.append(r"\begin{IEEEkeywords}" + latex_text(value.split("  ",1)[1]) + r"\end{IEEEkeywords}")
                    elif item.style is HEAD:
                        prefix = r"\section*{" if value == "REFERENCES" else r"\section{"
                        sections.append(prefix + latex_text(re.sub(r"^[IVX]+\. ", "", value).title()) + "}")
                    elif item.style is SUB:
                        sections.append(r"\subsection{" + latex_text(re.sub(r"^[A-Z]\. ", "", value)) + "}")
                    elif item.style in (SMALL, CAP):
                        sections.append(r"{\small\noindent " + latex_text(value) + r"\par}")
                    else:
                        sections.append(latex_text(value) + "\n")
                elif isinstance(item, Image):
                    image_number += 1
                    filename = f"figures/figure_{image_number:02}.png"
                    source = item.report_source
                    package.writestr(filename, source.getvalue() if isinstance(source, BytesIO) else source.read_bytes())
                    ratio = item.drawWidth / COL
                    sections.append(r"\noindent\makebox[\columnwidth]{\includegraphics[width="
                                    + f"{ratio:.3f}" + r"\columnwidth]{" + filename + r"}}\par")
                elif isinstance(item, Table):
                    widths = [max(.05, width/COL-.052) for width in item._argW]
                    spec = "|" + "|".join(r">{\raggedright\arraybackslash}p{" + f"{width:.3f}" + r"\columnwidth}"
                                          for width in widths) + "|"
                    contents = [r"\hline"]
                    for row in item._cellvalues:
                        contents.append(" & ".join(latex_text(cell.text) for cell in row) + r"\\\hline")
                    sections.append(r"{\small\noindent\setlength{\tabcolsep}{2pt}\begin{tabular}{" + spec + "}\n"
                                    + "\n".join(contents) + "\n" + r"\end{tabular}\par}")
                elif isinstance(item, Spacer) and item.height >= 4:
                    sections.append(r"\vspace{" + f"{item.height*.68:.2f}" + "pt}")
            if column_number != 2*len(pages):
                sections.append(r"\newpage")
        package.writestr("EchoVerify_Final_Report.tex", "\n".join(sections+[r"\end{document}"])+"\n")

if __name__ == "__main__":
    pages = first_half() + second_half()
    export_ieee_source(pages)
    render(pages)

