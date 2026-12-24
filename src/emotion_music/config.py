# common things used in all files, like emotion names and folder paths

from pathlib import Path

# order is important, model output index means this emotion only
# ex: output[3] is happy
EMOTIONS = ("angry", "disgust", "scared", "happy", "sad", "surprised", "neutral")

# FER-2013 dataset labels are numbers 0 to 6
# in dataset fear means scared and surprise means surprised in our project
FER2013_LABEL_TO_EMOTION = {
    0: "angry",
    1: "disgust",
    2: "scared",
    3: "happy",
    4: "sad",
    5: "surprised",
    6: "neutral",
}

# sometimes folder names or user input will be like fear, happiness etc
# so convert all of them to our emotion names
EMOTION_ALIASES = {
    "anger": "angry",
    "angry": "angry",
    "disgust": "disgust",
    "fear": "scared",
    "scared": "scared",
    "happy": "happy",
    "happiness": "happy",
    "sad": "sad",
    "sadness": "sad",
    "surprise": "surprised",
    "surprised": "surprised",
    "neutral": "neutral",
}

IMAGE_SIZE = 48   # model takes 48x48 face image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SONGS_CSV = PROJECT_ROOT / "data" / "sample_songs.csv"
DEFAULT_SONGS_DIR = PROJECT_ROOT / "songs"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

ORIGINAL_CASCADE_NAME = "haarcascade_frontalface_default.xml"
ORIGINAL_MODEL_NAME = "_mini_XCEPTION.106-0.65.hdf5"
REBUILT_MODEL_NAME = "emotion_model.keras"


def normalise_emotion(name):
    # clean the name and give proper emotion label
    key = str(name).strip().lower()
    if key not in EMOTION_ALIASES:
        raise ValueError(f"Unknown emotion {name!r}. Expected one of: {', '.join(EMOTIONS)}")
    return EMOTION_ALIASES[key]


def find_model_file(models_dir=None):
    # search trained model in models folder
    # if no model found return None, then app will run in demo mode
    folder = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    for name in (REBUILT_MODEL_NAME, ORIGINAL_MODEL_NAME, "emotion_model.hdf5"):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    if folder.is_dir():
        for pattern in ("*.keras", "*.hdf5", "*.h5"):
            matches = sorted(folder.glob(pattern))
            if matches:
                return matches[0]
    return None
