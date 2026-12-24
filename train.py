# train the emotion model and save it in models folder
# example: python train.py --fer2013-csv data/fer2013.csv --epochs 40

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from emotion_music.training import load_fer2013_csv, load_folder_dataset, train_model


def main():
    parser = argparse.ArgumentParser(description="Train the emotion classifier")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fer2013-csv", help="Path to fer2013.csv (emotion,pixels,Usage)")
    group.add_argument("--data-dir",
                       help="Folder dataset: <dir>/train/<emotion>/*.png and <dir>/test/<emotion>/*.png")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output-dir", default="models")
    args = parser.parse_args()

    # load data from csv file or from folders, whichever user gave
    if args.fer2013_csv:
        splits = load_fer2013_csv(args.fer2013_csv)
    else:
        splits = load_folder_dataset(args.data_dir)

    for name, (x, y) in splits.items():
        print(name + ":", len(x), "images")

    metrics = train_model(splits, output_dir=args.output_dir, epochs=args.epochs,
                          batch_size=args.batch_size, learning_rate=args.learning_rate)
    print(json.dumps(metrics, indent=2))
    print("Model saved to", Path(args.output_dir) / "emotion_model.keras")
    print("Now run:  python app.py --gui")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
