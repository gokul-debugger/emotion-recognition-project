# emotion-recognition-project

Face emotion recognition that **fuses several pretrained models** and adds the parts a bare classifier
lacks: face detection, tracking across frames, temporal smoothing, and a reproducible evaluation harness.

<p align="center">
  <img src="docs/batman-mode.gif" alt="Batman mode demo: built-in cartoon faces change with each emotion over a night-city backdrop" width="640">
</p>

<p align="center"><sub>Batman mode, drawn by this project's own code with its built-in cartoon faces on synthetic video.
Not a real detection and no one's face. You can swap in your own GIFs, see below.</sub></p>

## What is original here, and what is reused

Written for this project: probability fusion (arithmetic and geometric, weighted, with agreement and entropy
measures), the IoU face tracker, EMA smoothing with label hysteresis, the evaluation metrics and RAF-DB
harness, drawing, CLI and tests.

Reused, not trained or modified here:

| Component | Source | License |
|---|---|---|
| Emotion models `enet_b0_8_best_vgaf`, `enet_b2_8`, `mbf_va_mtl` (AffectNet-trained) and the ONNX runner | [EmotiEffLib / HSEmotion](https://github.com/sb-ai-lab/EmotiEffLib), installed from PyPI | Apache-2.0 code |
| Face detector `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo) | MIT (model), Apache-2.0 (repo) |
| OpenCV, NumPy, ONNX Runtime | PyPI | permissive |

Weight files are not stored in Git. EmotiEffLib downloads the emotion models to `~/.emotiefflib` on first use;
place the YuNet file in `weights/`.

**Data caveat:** the emotion models were trained on AffectNet and related datasets, whose terms are for research and
non-commercial use. The code license does not change that. Check the dataset terms before any commercial use.

## Pipeline

frame → YuNet detector → padded face crops → 3 models → 7-class probabilities each (Contempt dropped and renormalised)
→ fusion (geometric mean by default) → IoU tracker → EMA smoothing + label hysteresis → label, probabilities,
valence/arousal (from the multi-task model), model agreement.

## Results (RAF-DB test split, 3,068 images, no training or tuning on it)

| system | accuracy | macro F1 | mean class recall |
|---|---|---|---|
| enet_b0_8_best_vgaf | 0.723 | 0.592 | 0.665 |
| enet_b2_8 | 0.729 | 0.605 | 0.668 |
| mbf_va_mtl | 0.718 | 0.590 | 0.670 |
| fusion (mean) | 0.747 | 0.618 | 0.690 |
| **fusion (geometric)** | **0.750** | **0.621** | **0.695** |

Fusion beats the best single model by about 2 points of accuracy. This is a zero-shot test of AffectNet-trained models
on a different dataset, so it is not comparable to models fine-tuned on RAF-DB or to published RAF-DB state of the art.
Results come from one run; no confidence intervals were computed.

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/emotion-recognition image photo.jpg -o out.png          # detect, classify, annotate
.venv/bin/emotion-recognition image face_crop.jpg --aligned       # already-cropped face
.venv/bin/emotion-recognition video clip.mp4                      # annotated video + per-frame CSV
.venv/bin/emotion-recognition webcam                              # live, press q
.venv/bin/emotion-recognition eval <folder with 1..7 subfolders>  # read-only evaluation
.venv/bin/pytest
```

`notebooks/analysis.ipynb` is the full analysis (class balance, per-class results, confusion matrix, agreement,
calibration, weight sensitivity, speed, smoothing) with outputs saved. To re-run it, set `RAFDB_TEST_DIR` to a RAF-DB
style test folder (subfolders `1`..`7`).

## Dashboard

```bash
.venv/bin/pip install -e ".[dashboard]"
.venv/bin/emotion-recognition dashboard          # opens http://127.0.0.1:8501 in your browser
```

A local Streamlit app for the webcam or an uploaded video, in a dark theme with a colour per emotion: live annotated video
(optionally with your overlay GIFs), coloured probability bars for the largest face, a stacked colour timeline of all
emotions, and a sidebar readout with an emotion card (emoji and confidence), gradient valence and arousal bars and a
valence/arousal map with a short trail. Settings (contempt on/off, fusion method, head-turn
limit, smoothing, overlays) are in the sidebar. It is bound to `127.0.0.1`, Streamlit usage statistics are switched
off, and frames are neither saved nor sent anywhere. The camera is read by the process that launched it, so on macOS
that app needs camera permission. It is meant for local use, not for hosting.

## Batman mode

```bash
.venv/bin/emotion-recognition webcam --batman
.venv/bin/emotion-recognition dashboard --batman     # or flip the "Batman mode" switch in the sidebar
```

A fun preset: it turns the animated overlays on, so the box on each face is replaced by a GIF that restarts on every
emotion change, and (in the dashboard) switches to a black-and-yellow look. **No GIFs are bundled.** Put your own in
`./overlays/` with the emotion in the file name (for example `happy batman.gif`), as described under overlays above;
an emotion without a matching GIF falls back to a built-in cartoon face. The `overlays/` folder is Git-ignored so
third-party artwork is never committed. This is a personal, unofficial theme and is not affiliated with or endorsed by
any rights holder.

<p align="center">
  <img src="docs/dashboard-batman.jpg" alt="The dashboard in Batman mode: black-and-yellow theme, emotion card, gradient valence and arousal bars, probability bars, chips and a colour timeline" width="820">
</p>

<p align="center"><sub>The dashboard in Batman mode, shown with synthetic stand-in video and the built-in cartoon face.</sub></p>

## Contempt and valence/arousal (live)

Live, image and video modes now report **8 emotions**: the 7 above plus **contempt**, the eighth AffectNet class
(`--no-contempt` turns it off). Each face also gets a small **valence/arousal map**: the horizontal axis runs from
negative to positive valence, the vertical axis from calm to intense, with the smoothed values printed beneath
(`V +0.35 A -0.10`). They come from the multi-task model only, are roughly in [-1, 1], and are clipped for display.
The video CSV and the `image` command also print them.

Caveats: RAF-DB has no contempt class, so contempt and the valence/arousal values are **not evaluated** here, and the
RAF-DB results below remain 7-class. Contempt is a subtle, ambiguous expression that models usually recognise poorly,
so treat it as a rough guess. Overlay GIFs can also be named for contempt (`contempt`, `smirk`, `smug`, ...); without
one it uses `default.gif` or the built-in smirking cartoon.

## Robustness for live use

- **Detection:** YuNet runs on a downscaled frame; if it finds nothing it retries once on a brightness-corrected copy
  with a lower score threshold (helps dark or backlit rooms). The corrected copy is used for detection only.
- **Turned faces:** from YuNet's landmarks the head turn is estimated (nose offset from the eye midpoint, in
  inter-eye distances). Faces turned beyond `--max-yaw` (default 0.45) are tracked but not classified; they keep their
  last label, are marked as held, and a never-seen turned face shows "turn to face the camera". The threshold is a
  starting value and has not been calibrated on a labelled set.
- **Tracking:** a face keeps its identity through dropouts of up to 30 frames, and is re-attached by position when it
  reappears without box overlap.

## Animated overlays

`--overlays` replaces each face's box with an animation that restarts every time that face's emotion label changes
(works for `image`, `video` and `webcam`). No artwork is bundled. Without any files it draws a built-in cartoon face.
To use your own GIFs, put them in an `overlays/` folder (Git-ignored). A GIF is assigned to an emotion when its file
name contains the emotion name or a synonym (for example `sad clip.gif`, `surprised.gif`, `ugh-clip.gif` for disgust),
or when it sits in a subfolder named after the emotion (`overlays/happy/*.gif`). If several GIFs match one emotion, one
is picked at random each time the emotion changes. `overlays/default.gif` is used for emotions with none, and the
built-in cartoon for the rest. Files that match no emotion (or several) are listed at start-up and left unused.
Only use GIFs you own or are licensed to use. GIFs with transparent backgrounds look best.

```bash
.venv/bin/emotion-recognition webcam --overlays
```

## Dataset

Evaluation uses the RAF-DB test split (3,068 aligned face images, 7 classes; `happy` is 39% of it, `fear` 2.4%).
RAF-DB is obtained separately from its authors under their terms and is **not** included here; the notebook does not
display or store any dataset image. Per-class F1 and the confusion matrix are in the notebook because overall accuracy
is dominated by the `happy` class.

## Project structure

```
src/emotion_recognition/   detect.py (YuNet) · models.py · fusion.py · track.py (tracking + smoothing)
                           pipeline.py · evaluate.py · viz.py · cli.py
notebooks/analysis.ipynb   executed analysis with figures
tests/                     unit tests for fusion, tracking, smoothing, metrics, end-to-end
weights/                   YuNet detector file (not in Git)
```

## Future work

Fine-tune the fusion on a held-out validation split, test on real webcam and video footage, and add a per-face
uncertainty display driven by model agreement.

## Limitations

- Detection and tracking were tested only on a synthetic composite (a face pasted onto a plain background); the
  webcam and video modes have not been exercised on real footage.
- Static expression models see one frame at a time and read posed or exaggerated expressions best.
  Labels describe facial configuration, not inner emotional state.
- Contempt is dropped to match the 7-class RAF-DB label set.
- Not validated for any clinical, hiring, surveillance or other high-stakes use.
