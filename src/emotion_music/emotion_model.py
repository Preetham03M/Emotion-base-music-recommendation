# emotion prediction using our trained CNN model
# if model file is not there, demo mode will be used
# in demo mode user selects emotion manually, we don't fake prediction

from pathlib import Path

import numpy as np

from .config import EMOTIONS, normalise_emotion


class EmotionModelUnavailable(RuntimeError):
    pass


class EmotionPrediction:
    # small class to store result, like label and confidence
    def __init__(self, label, confidence, probabilities, is_demo=False):
        self.label = label
        self.confidence = confidence
        self.probabilities = probabilities
        self.is_demo = is_demo


def prediction_from_probabilities(probabilities, is_demo=False):
    # model gives 7 values, biggest value is our emotion
    probs = np.asarray(probabilities, dtype=np.float64).ravel()
    if probs.shape != (len(EMOTIONS),):
        raise ValueError(
            f"Model must output {len(EMOTIONS)} probabilities, got shape {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model output contains NaN/inf values")

    index = int(np.argmax(probs))
    all_probs = {}
    for i in range(len(EMOTIONS)):
        all_probs[EMOTIONS[i]] = float(probs[i])
    return EmotionPrediction(EMOTIONS[index], float(probs[index]), all_probs,
                             is_demo=is_demo)


class KerasEmotionClassifier:
    # loads trained model file and predicts emotion
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise EmotionModelUnavailable(f"Model file not found: {self.model_path}")

        try:
            try:
                from tensorflow.keras.models import load_model
            except ImportError:
                from keras.models import load_model
        except ImportError as exc:
            raise EmotionModelUnavailable(
                "TensorFlow/Keras is not installed. Install requirements.txt "
                "to run real emotion prediction, or use demo mode.") from exc

        self.model = load_model(str(self.model_path), compile=False)

    def predict(self, batch):
        # batch shape should be (1, 48, 48, 1)
        if batch.shape[1:] != (48, 48, 1):
            raise ValueError(f"Expected input shape (N, 48, 48, 1), got {batch.shape}")
        probabilities = self.model.predict(batch, verbose=0)[0]
        return prediction_from_probabilities(probabilities, is_demo=False)


class DemoEmotionClassifier:
    # used when trained model is not available
    def predict_manual(self, emotion):
        label = normalise_emotion(emotion)
        probabilities = {name: 0.0 for name in EMOTIONS}
        probabilities[label] = 1.0
        return EmotionPrediction(label, 1.0, probabilities, is_demo=True)
