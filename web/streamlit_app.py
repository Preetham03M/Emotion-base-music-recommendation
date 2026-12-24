# web version of our project using streamlit, for deploying online
# upload photo or use camera -> detect face -> predict emotion -> show songs
# if model file is missing, demo mode will show and user selects emotion

import csv
from pathlib import Path

import streamlit as st
from PIL import Image

EMOTIONS = ["angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"]
REPO_ROOT = Path(__file__).resolve().parent.parent
SONGS_CSV = REPO_ROOT / "data" / "sample_songs.csv"
MODEL_PATH = REPO_ROOT / "models" / "emotion_model.keras"


def load_songs():
    with SONGS_CSV.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def recommend(songs, emotion):
    result = []
    for song in songs:
        if song["emotion"].strip().lower() == emotion:
            result.append(song)
    return result


def detect_faces(image):
    # haar cascade face detection, same settings like desktop app
    try:
        import cv2
        import numpy as np
    except ImportError:
        return image, None, None

    rgb = image.convert("RGB")
    frame = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(30, 30))

    # draw green box around faces
    for x, y, w, h in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 3)
    annotated = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return annotated, faces, gray


@st.cache_resource(show_spinner="Loading emotion model...")
def load_model():
    # load once and keep in cache, otherwise it will load again and again
    if not MODEL_PATH.is_file():
        return None
    from tensorflow import keras
    return keras.models.load_model(str(MODEL_PATH))


def predict_emotion(model, gray, faces):
    # take biggest face, resize 48x48, divide by 255, predict
    import cv2
    import numpy as np

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = gray[y:y + h, x:x + w]
    face = cv2.resize(face, (48, 48)).astype("float32") / 255.0
    probabilities = model.predict(face.reshape(1, 48, 48, 1), verbose=0)[0]
    index = int(np.argmax(probabilities))
    return EMOTIONS[index], float(probabilities[index]), probabilities


def main():
    st.set_page_config(page_title="Emotion Based Music Recommendation",
                       page_icon="🎵", layout="centered")
    st.title("🎵 Emotion Based Music Recommendation System")

    model = load_model()
    if model is None:
        st.warning("DEMO MODE: trained model file not found, so pick the emotion "
                   "manually below. Face detection and song recommendation are real.")
    else:
        st.success("Real model loaded: emotion is predicted from your face photo.")

    st.write("Upload a face photo or use your camera. The app detects the face, "
             "predicts the emotion, and recommends matching songs.")
    st.info("Live mood detection (continuous webcam) is available in the desktop "
            "app. Here, take a camera photo and it will predict your mood.")

    # radio button, not tabs - tabs start camera even when not selected
    option = st.radio("Choose one", ["Upload photo", "Use camera"],
                      horizontal=True)
    image = None
    if option == "Upload photo":
        uploaded = st.file_uploader("Upload Image With Face",
                                    type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            image = Image.open(uploaded)
    else:
        # camera starts only when user ticks this, untick to stop it
        if st.checkbox("Start camera"):
            shot = st.camera_input("Take a photo")
            if shot is not None:
                image = Image.open(shot)
        else:
            st.write("Tick Start camera when you are ready. "
                     "Untick it to stop the camera.")

    emotion = None
    if image is not None:
        annotated, faces, gray = detect_faces(image)
        st.image(annotated, caption="Face detection result")

        if faces is None:
            st.info("OpenCV is not available in this environment.")
        elif len(faces) == 0:
            st.error("No face detected. Try a clear, front-facing photo.")
        else:
            st.success(f"{len(faces)} face(s) detected.")
            if model is not None:
                emotion, confidence, probabilities = predict_emotion(model, gray, faces)
                st.subheader(f"Predicted emotion: {emotion} ({confidence:.1%})")
                # show all emotion chances as simple bars
                for i, name in enumerate(EMOTIONS):
                    chance = float(probabilities[i])
                    st.write(name + ": " + str(round(chance * 100, 1)) + "%")
                    st.progress(chance)

    # if emotion not predicted, user selects manually
    if emotion is None:
        emotion = st.selectbox("Emotion", EMOTIONS, index=EMOTIONS.index("happy"))

    songs = recommend(load_songs(), emotion)
    st.subheader(f"Recommended songs for '{emotion}'")
    if not songs:
        st.info("No songs in the catalogue for this emotion yet.")
    for song in songs:
        st.markdown(f"**{song['title']}** — {song['artist']} ({song['genre']})")
        if song.get("source"):
            st.link_button("▶ Play Song", song["source"])

    st.divider()
    st.caption("B.Tech major project rebuild (Vaagdevi College of Engineering, "
               "CSE AI&ML, 2023–2024). Flow: image → Haar face detection → "
               "48×48 grayscale → mini-XCEPTION CNN (7 emotions) → songs by emotion.")


if __name__ == "__main__":
    main()
