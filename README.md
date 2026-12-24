# Emotion Based Music Recommendation System

A music recommendation app that detects facial emotion and suggests songs matching the mood.

**Live app:** https://emotion-base-music-preetham.streamlit.app/

## How it works

```text
Face photo / webcam
    -> Haar cascade face detection (OpenCV)
    -> face crop resized to 48x48 grayscale
    -> mini-XCEPTION style CNN (TensorFlow / Keras)
    -> emotion prediction with confidence
    -> songs recommended for that emotion
```

Emotions detected: angry, disgust, scared, happy, sad, surprised and neutral.

## Features

- Upload a face photo and get emotion prediction with confidence for all 7 emotions
- Use camera in the web app to take a photo and predict mood
- Live mood detection in the desktop app — webcam keeps checking the face and song list changes when mood changes
- Song recommendations for the detected emotion
- Desktop app (Tkinter) and web app (Streamlit)

## Tech stack

- Python 3.11
- TensorFlow / Keras — emotion CNN model
- OpenCV — Haar cascade face detection
- Streamlit — web app deployment
- Tkinter — desktop app

## Model

The model is a mini-XCEPTION style CNN trained on the FER-2013 facial expression dataset.

- Training images: 28,709
- Validation images: 3,589
- Test images: 3,589
- Epochs: 40
- Best validation accuracy: 62.9%
- **Test accuracy: 63.9%**

Per-class test accuracy:

| Emotion | Accuracy |
| --- | --- |
| Happy | 81.6% |
| Surprised | 77.4% |
| Disgust | 67.3% |
| Neutral | 65.0% |
| Sad | 57.1% |
| Angry | 56.4% |
| Scared | 37.1% |

Full metrics are in `models/training_metrics.json`.

## Run the desktop app

```bash
git clone https://github.com/Preetham03M/Emotion-base-music-recommendation.git
cd Emotion-base-music-recommendation
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py --gui
```

For live mood detection from webcam:

```bash
python app.py --live
```

Click **Start Live Mood** in the app, or use the command above. Press **q** on the camera window to stop.

## Run the web app locally

```bash
pip install -r web/requirements.txt
streamlit run web/streamlit_app.py
```

## Train the model

Download `fer2013.csv` from Kaggle and place it in the `data/` folder, then run:

```bash
python train.py --fer2013-csv data/fer2013.csv --epochs 40 --batch-size 64
```

Trained model and metrics are saved in the `models/` folder.

## Project structure

```text
app.py                  desktop app entry point
train.py                model training
src/emotion_music/      face detection, preprocessing, model, recommender, GUI
web/streamlit_app.py    Streamlit web app
data/sample_songs.csv   song catalogue by emotion
models/                 trained model and training metrics
tests/                  unit tests
```

## Tests

```bash
python -m unittest discover -s tests
```

## Limitations

- Works best with one clear, front-facing face and good lighting
- Facial expression does not always show the real inner emotion, so predictions can be wrong sometimes, mainly for scared and angry
- Song recommendation is based on emotion matching; personal taste and listening history are not used yet

## Future scope

- Personalised recommendations using user feedback and listening history
- Better model with a larger dataset
- Playlist generation based on mood changes

## Author

Preetham Manigonda
