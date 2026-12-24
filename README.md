# Emotion-Based Music Recommendation System

A desktop app that detects a person's facial emotion from an uploaded photo
and recommends songs matching that emotion.

```text
Upload image -> Haar-cascade face detection -> 48x48 grayscale face crop
-> mini-XCEPTION-style CNN (7 emotions) -> songs for that emotion -> play
```

Emotions: `angry, disgust, scared, happy, sad, surprised, neutral`

## About this repository (honest note)

This is a **rebuild** of a B.Tech major project (Vaagdevi College of
Engineering, CSE AI&ML, 2023–2024; team: Preetham M, Nikhil P, Mujib MD,
Vinod Kumar K, Raviteja M; guide: Mrs. G. Vijayalaxmi) whose original code
was lost. It was reconstructed from the surviving project report, PPT and a
4-page code listing. The original Tkinter UI flow, Haar-cascade settings,
48×48 preprocessing, emotion label order, and file-name-based song matching
are preserved; bugs found in the surviving code are fixed and listed in
[EVIDENCE_AND_DISCREPANCIES.md](EVIDENCE_AND_DISCREPANCIES.md), which also
documents every place where the original documents disagree with each other
(for example, the report's wearable-sensor description vs. the face-image
code that was actually built, and three different accuracy claims).

The original trained model file (`_mini_XCEPTION.106-0.65.hdf5`), dataset,
song files and test images did **not** survive. So:

- With no model in `models/`, the app runs in clearly labelled **DEMO MODE**
  (you pick the emotion manually; recommendation and playback work fully).
- `train.py` retrains the emotion CNN so you can produce real weights.

## Architecture

| Module | File | Job |
|---|---|---|
| Config | `src/emotion_music/config.py` | Emotion labels (original order), paths |
| Face detection | `src/emotion_music/face_detection.py` | OpenCV Haar cascade, original settings (`scaleFactor=1.1, minNeighbors=5, minSize=(30,30)`) |
| Preprocessing | `src/emotion_music/preprocessing.py` | Largest face, crop, resize 48×48, scale to [0,1], shape `(1,48,48,1)` |
| Emotion model | `src/emotion_music/emotion_model.py` | Keras model inference, or honest demo fallback |
| Recommender | `src/emotion_music/recommender.py` | Emotion → songs (local `songs/` files + CSV catalogue) |
| Player | `src/emotion_music/player.py` | Local playback via `playsound`, or open web link |
| GUI | `src/emotion_music/gui.py` | Tkinter UI matching the original screens |
| CLI | `src/emotion_music/cli.py` | Command-line demo / image prediction |
| Training | `src/emotion_music/training.py`, `train.py` | Dataset loading + mini-XCEPTION-style CNN training |

Recommendation logic (original rule, kept): a song is recommended when it
matches the detected emotion label — originally by file name in `songs/`
(e.g. `disgust.mp3`), now also via `data/sample_songs.csv`.

## Setup

Python **3.11** is recommended (best TensorFlow wheel support).

```bash
git clone <your-repo-url>
cd emotion-music-rebuild
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Demo mode and the unit tests only need `numpy` and `Pillow`:

```bash
pip install numpy==1.26.4 Pillow==10.4.0
```

## Run

```bash
python app.py --gui                    # desktop UI (original-style)
python app.py --gui --demo             # desktop UI, manual emotion (no model needed)
python app.py --demo --emotion happy   # command-line demo
python app.py --image images/face.jpg  # real prediction (needs trained model + OpenCV)
python app.py --live                   # desktop UI + live mood from webcam
```

GUI flow (same as the original): **Upload Image With Face** →
**Preprocess & Detect Face in Image** → **Detect Emotion** → pick from the
**Predicted Song** dropdown → **Play Song**.

## Live mood detection

Click **Start Live Mood** in the desktop app (or run `python app.py --live`).
Webcam will open, it will look at your face, detect your mood again and
again, and song list will change automatically when your mood changes.
Press **q** on camera window or **Stop Live Mood** button to stop.
Music will not play automatically, pick a song and press **Play Song**.
This needs the trained model in `models/` and a webcam. In demo mode
live mood will not start.

Local songs: put your own audio files in `songs/` named with the emotion,
e.g. `songs/happy_song1.mp3` (see `songs/README.md`). Without local files,
sample catalogue entries open a YouTube search in your browser. No
copyrighted audio is included in this repo.

## Dataset

The original documents never name the training dataset. The 48×48 grayscale
input and the 7 emotion labels in the surviving code match the public
**FER-2013** dataset, so the training script accepts FER-2013 as the
replacement dataset (label mapping: `fear → scared`, `surprise →
surprised`). This is a rebuild decision, not a documented original fact —
see the evidence file.

Download FER-2013 yourself (Kaggle: "FER-2013" / "Challenges in
Representation Learning: Facial Expression Recognition Challenge"; check its
licence/terms) and place `fer2013.csv` in `data/`. Nothing is downloaded
automatically. Alternatively use your own folder dataset:

```text
data/faces/train/happy/*.png   data/faces/train/sad/*.png   ...
data/faces/test/happy/*.png    data/faces/test/sad/*.png    ...
```

## Train

```bash
python train.py --fer2013-csv data/fer2013.csv --epochs 60
# or
python train.py --data-dir data/faces --epochs 60
```

This trains a compact mini-XCEPTION-style CNN (separable-convolution
residual modules, global average pooling, softmax over 7 emotions) with
light augmentation, class weights (FER-2013 "disgust" is rare), best-model
checkpointing, early stopping and learning-rate reduction. Outputs in
`models/`: `emotion_model.keras`, `labels.json`, `training_metrics.json`
(validation/test accuracy, per-class accuracy, confusion matrix). Then run
`python app.py --gui` for real predictions. A laptop GPU helps but CPU
training also works (slower); reduce `--epochs` for a quick first run.

If you ever find the original `_mini_XCEPTION.106-0.65.hdf5`, drop it into
`models/` and the app will load it directly.

## Results (as documented — read carefully)

The original documents contain **three conflicting accuracy claims**, none
backed by a documented experiment for the face classifier:

| Claim | Source | Problem |
|---|---|---|
| ~65% | Model file name `_mini_XCEPTION.106-0.65.hdf5` | Inference from checkpoint naming; unconfirmed, but realistic for 7-class FER-style recognition |
| "up to 90%" | Report output-screens note | No experiment/split/metrics given |
| 71.53% arousal / 71.04% valence | Report conclusion + PPT | Describes a wearable physiological-sensor study, not the face-image app |

So the honest statement is: **the original face model's measured accuracy
was not documented**. After retraining, report the numbers from your own
`models/training_metrics.json` instead. Full analysis:
[EVIDENCE_AND_DISCREPANCIES.md](EVIDENCE_AND_DISCREPANCIES.md).

## Tests

```bash
python -m unittest discover -s tests -v
python -m compileall app.py train.py src tests
```

Tests cover preprocessing (shape/range/largest-face), emotion label order
and FER-2013 mapping, recommendation matching (including the original
`songs/` file-name rule), and training-data parsing. They run headlessly
without OpenCV/TensorFlow.

## Screenshots

Placeholder — add yours in `docs/screenshots/` (guide inside) after running
the app, then link them here. Original output screens are described in the
evidence file (home → face detected → "disgust" popup → `disgust.mp3`).

## Limitations & future scope

- One face at a time, front-facing works best (Haar cascade). Original
  design was single uploaded image; live webcam mood detection is added
  in the desktop app now.
- Facial expression is an imperfect proxy for inner emotion; predictions
  can be wrong, especially for disgust/scared/surprised.
- Recommendation is emotion-label matching only — no personal taste,
  history, or feedback learning yet.
- Future scope (from the original report): wearable physiological sensors
  (heart-rate variability, skin conductance, temperature) for continuous
  emotion tracking, webcam/real-time inference, feedback-based
  personalisation, and a larger/better dataset.

## Interview preparation

See [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md) — simple-English explanations,
likely questions with honest answers, and a live-demo checklist.

## Licence

No licence has been chosen yet. Add one (e.g. MIT) before publishing if you
want others to reuse the code. Dataset and any local songs keep their own
licences and are git-ignored.
