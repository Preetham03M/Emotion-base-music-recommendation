# command line part of the project
# mostly we use --gui, other options are for testing in terminal

import argparse
import sys

from .config import DEFAULT_SONGS_CSV, DEFAULT_SONGS_DIR, EMOTIONS, find_model_file
from .emotion_model import DemoEmotionClassifier, KerasEmotionClassifier
from .recommender import recommend_for_emotion


def print_recommendations(emotion):
    songs = recommend_for_emotion(emotion, songs_csv=DEFAULT_SONGS_CSV,
                                  songs_dir=DEFAULT_SONGS_DIR)
    print(f"Recommended songs for emotion '{emotion}':")
    if not songs:
        print("  (none found -- add files to songs/ or rows to data/sample_songs.csv)")
    for song in songs:
        source = song.source or song.youtube_search_url()
        print(f"  - {song.title} | {song.artist} | {song.genre} | {source}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Emotion-Based Music Recommendation System (rebuild)")
    parser.add_argument("--gui", action="store_true", help="Open the Tkinter desktop UI")
    parser.add_argument("--live", action="store_true",
                        help="Open desktop UI and start live mood detection from webcam")
    parser.add_argument("--demo", action="store_true",
                        help="Demo mode: no model needed, emotion is chosen manually")
    parser.add_argument("--emotion", choices=list(EMOTIONS), default="happy",
                        help="Emotion to use in demo mode (default: happy)")
    parser.add_argument("--image", help="Predict emotion from an image file (needs model + OpenCV)")
    parser.add_argument("--model", help="Path to trained model (.keras/.hdf5); default: search models/")
    parser.add_argument("--play", action="store_true",
                        help="Play/open the first recommended song (local file or browser link)")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    # if --gui or --live given, open the window (--live also starts webcam)
    if args.gui or args.live:
        from .gui import main as gui_main
        gui_main(model_path=args.model, force_demo=args.demo, auto_live=args.live)
        return 0

    if args.image:
        # real prediction from photo, for this trained model should be there
        model_path = args.model or find_model_file()
        if model_path is None:
            print("No trained model found in models/. Train one first "
                  "(python train.py --help) or use --demo --emotion <emotion>.",
                  file=sys.stderr)
            return 2

        from .face_detection import HaarFaceDetector, load_grayscale_image
        from .preprocessing import largest_face, preprocess_face

        gray = load_grayscale_image(args.image)
        faces = HaarFaceDetector().detect(gray)
        print(f"Total number of faces detected : {len(faces)}")
        if not faces:
            print("No face detected in uploaded image.", file=sys.stderr)
            return 1

        # take biggest face, convert to 48x48 and give to model
        batch = preprocess_face(gray, largest_face(faces))
        prediction = KerasEmotionClassifier(model_path).predict(batch)
        print(f"Emotion Detected As : {prediction.label} "
              f"({prediction.confidence:.1%} confidence)")
        emotion = prediction.label
    else:
        # demo mode, user only selects emotion, no prediction happens
        prediction = DemoEmotionClassifier().predict_manual(args.emotion)
        print(f"DEMO MODE (no model prediction). Emotion: {prediction.label}")
        emotion = prediction.label

    print_recommendations(emotion)

    if args.play:
        songs = recommend_for_emotion(emotion, songs_csv=DEFAULT_SONGS_CSV,
                                      songs_dir=DEFAULT_SONGS_DIR)
        if songs:
            from .player import play_song
            print(play_song(songs[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
