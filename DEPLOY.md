# Deploy this project (free, live link)

The desktop app (Tkinter) cannot be deployed to the web as-is, so `web/`
contains a Streamlit web version: photo/camera upload, real OpenCV Haar
face detection, real emotion prediction from `models/emotion_model.keras`
(retrained on FER-2013), and song recommendations with Play buttons.

## Step 1 — Put the code + trained model on GitHub

1. Go to github.com, sign in, click **New repository**.
2. Name: `emotion-based-music-recommendation`, Public, Create.
3. On the empty repo page click **uploading an existing file**.
4. Drag in the project files/folders from your laptop folder.
   MUST include: `web/`, `data/sample_songs.csv`,
   `models/emotion_model.keras`, `models/labels.json`,
   `models/training_metrics.json`, `src/`, `app.py`, `train.py`,
   `README.md`, `.streamlit/`.
   Do NOT upload `.venv`, `.venv311`, or `data/fer2013.csv`
   (huge, and they break things). If drag-and-drop includes them,
   remove them before committing.
5. Commit changes.

## Step 2 — Deploy on Streamlit Community Cloud (free)

1. Go to share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Yup, I have an app**.
3. Repository: your `emotion-based-music-recommendation`
4. Branch: `main`
5. Main file path: `web/streamlit_app.py`
6. Advanced settings → Python version: **3.11** (TensorFlow 2.16.1 needs it)
7. Click **Deploy**. First build takes several minutes (TensorFlow is big).
8. You get a live link like
   `https://emotion-based-music-recommendation.streamlit.app`

Streamlit reads `web/requirements.txt` next to the entrypoint file.

## Honest note for interviews

The original trained model file was lost, so this model was retrained on
the public FER-2013 dataset (48x48 grayscale, 7 emotions). Report the
real accuracy from `models/training_metrics.json`, not the conflicting
numbers in the old report.
