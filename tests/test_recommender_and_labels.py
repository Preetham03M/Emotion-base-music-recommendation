import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emotion_music.config import EMOTIONS, FER2013_LABEL_TO_EMOTION, normalise_emotion
from emotion_music.emotion_model import DemoEmotionClassifier, prediction_from_probabilities
from emotion_music.recommender import (
    emotions_with_songs,
    load_songs_csv,
    recommend,
    recommend_for_emotion,
    scan_songs_folder,
)
from emotion_music.training import class_weights, confusion_matrix, parse_fer2013_row

ROOT = Path(__file__).resolve().parents[1]


class TestLabels(unittest.TestCase):
    def test_original_emotion_order(self):
        # Exact order from PROJECT_CODE.pdf p.1 -- model output index meaning.
        self.assertEqual(
            EMOTIONS,
            ("angry", "disgust", "scared", "happy", "sad", "surprised", "neutral"),
        )

    def test_fer2013_mapping(self):
        self.assertEqual(FER2013_LABEL_TO_EMOTION[2], "scared")     # fear
        self.assertEqual(FER2013_LABEL_TO_EMOTION[5], "surprised")  # surprise
        for index, emotion in FER2013_LABEL_TO_EMOTION.items():
            self.assertEqual(EMOTIONS[index], emotion)

    def test_aliases(self):
        self.assertEqual(normalise_emotion("Fear"), "scared")
        self.assertEqual(normalise_emotion(" surprise "), "surprised")
        with self.assertRaises(ValueError):
            normalise_emotion("sleepy")

    def test_prediction_from_probabilities(self):
        probs = [0.05, 0.05, 0.05, 0.70, 0.05, 0.05, 0.05]
        prediction = prediction_from_probabilities(probs)
        self.assertEqual(prediction.label, "happy")
        self.assertAlmostEqual(prediction.confidence, 0.70)
        with self.assertRaises(ValueError):
            prediction_from_probabilities([0.5, 0.5])

    def test_demo_classifier_is_labelled_demo(self):
        prediction = DemoEmotionClassifier().predict_manual("sad")
        self.assertEqual(prediction.label, "sad")
        self.assertTrue(prediction.is_demo)


class TestRecommender(unittest.TestCase):
    def setUp(self):
        self.songs = load_songs_csv(ROOT / "data" / "sample_songs.csv")

    def test_sample_catalogue_covers_all_emotions(self):
        counts = emotions_with_songs(self.songs)
        for emotion in EMOTIONS:
            self.assertGreaterEqual(counts[emotion], 1, emotion)

    def test_recommend_only_matching_emotion(self):
        happy = recommend(self.songs, "happy")
        self.assertTrue(happy)
        self.assertTrue(all(song.emotion == "happy" for song in happy))

    def test_recommend_limit_and_alias(self):
        self.assertEqual(len(recommend(self.songs, "fear", limit=1)), 1)

    def test_scan_songs_folder_original_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "disgust.mp3").write_bytes(b"fake")       # report example
            (folder / "happy_song.mp3").write_bytes(b"fake")
            (folder / "unhappy_song.mp3").write_bytes(b"fake")  # must NOT match happy
            (folder / "notes.txt").write_text("happy")
            disgust = scan_songs_folder(folder, "disgust")
            self.assertEqual([s.title for s in disgust], ["disgust"])
            happy = scan_songs_folder(folder, "happy")
            self.assertEqual([s.title for s in happy], ["happy_song"])

    def test_recommend_for_emotion_combines_sources(self):
        songs = recommend_for_emotion(
            "neutral",
            songs_csv=ROOT / "data" / "sample_songs.csv",
            songs_dir=ROOT / "songs",
        )
        self.assertTrue(songs)
        self.assertTrue(all(song.emotion == "neutral" for song in songs))


class TestTrainingHelpers(unittest.TestCase):
    def test_parse_fer2013_row(self):
        pixels = " ".join(["255"] * (48 * 48))
        label, image = parse_fer2013_row("3", pixels)  # 3 = happy
        self.assertEqual(EMOTIONS[label], "happy")
        self.assertEqual(image.shape, (48, 48))
        self.assertAlmostEqual(float(image.max()), 1.0)

    def test_parse_fer2013_row_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            parse_fer2013_row("9", " ".join(["0"] * (48 * 48)))
        with self.assertRaises(ValueError):
            parse_fer2013_row("0", "1 2 3")

    def test_class_weights_and_confusion_matrix(self):
        import numpy as np

        weights = class_weights(np.array([0, 0, 0, 1]))
        self.assertGreater(weights[1], weights[0])
        matrix = confusion_matrix(np.array([3, 3, 4]), np.array([3, 4, 4]))
        self.assertEqual(matrix[3, 3], 1)
        self.assertEqual(matrix[3, 4], 1)
        self.assertEqual(matrix[4, 4], 1)


if __name__ == "__main__":
    unittest.main()
