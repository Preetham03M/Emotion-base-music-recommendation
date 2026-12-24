# training code for emotion model
# dataset we used is FER-2013, it has 48x48 gray face images
# and 7 emotions, same like our project needs
# run from train.py, ex: python train.py --fer2013-csv data/fer2013.csv --epochs 40

import csv
import json
from pathlib import Path

import numpy as np

from .config import EMOTIONS, FER2013_LABEL_TO_EMOTION, IMAGE_SIZE, normalise_emotion

EMOTION_TO_INDEX = {name: i for i, name in enumerate(EMOTIONS)}


def parse_fer2013_row(emotion_value, pixels_value):
    # one row in csv = one face image
    # emotion is number 0-6, pixels is 2304 numbers (48x48)
    label = int(emotion_value)
    if label not in FER2013_LABEL_TO_EMOTION:
        raise ValueError(f"FER-2013 emotion label must be 0-6, got {label}")

    pixels = np.fromstring(pixels_value, dtype=np.float32, sep=" ")
    if pixels.size != IMAGE_SIZE * IMAGE_SIZE:
        raise ValueError(f"Expected {IMAGE_SIZE * IMAGE_SIZE} pixels, got {pixels.size}")

    image = pixels.reshape(IMAGE_SIZE, IMAGE_SIZE) / 255.0
    emotion_name = FER2013_LABEL_TO_EMOTION[label]
    return EMOTION_TO_INDEX[emotion_name], image


def load_fer2013_csv(csv_path):
    # Usage column tells train / validation / test
    # Training -> train, PublicTest -> validation, PrivateTest -> test
    splits = {"train": ([], []), "validation": ([], []), "test": ([], [])}
    usage_map = {"Training": "train", "PublicTest": "validation", "PrivateTest": "test"}

    with Path(csv_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = usage_map.get((row.get("Usage") or "").strip())
            if split is None:
                continue
            label, image = parse_fer2013_row(row["emotion"], row["pixels"])
            splits[split][0].append(image)
            splits[split][1].append(label)

    # convert lists to numpy arrays, shape (N, 48, 48, 1)
    result = {}
    for name, (images, labels) in splits.items():
        if images:
            x = np.asarray(images, dtype=np.float32).reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
            y = np.asarray(labels, dtype=np.int64)
            result[name] = (x, y)

    if "train" not in result:
        raise ValueError(f"No Training rows found in {csv_path}")
    return result


def load_folder_dataset(data_dir):
    # another option, images kept in folders like train/happy/*.png
    from PIL import Image

    root = Path(data_dir)
    result = {}
    for split in ("train", "validation", "test"):
        split_dir = root / split
        if not split_dir.is_dir():
            continue

        images, labels = [], []
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            try:
                emotion = normalise_emotion(class_dir.name)
            except ValueError:
                continue   # not an emotion folder, skip it

            for image_path in sorted(class_dir.iterdir()):
                if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                    continue
                with Image.open(image_path) as img:
                    gray = img.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE))
                    images.append(np.asarray(gray, dtype=np.float32) / 255.0)
                labels.append(EMOTION_TO_INDEX[emotion])

        if images:
            x = np.asarray(images, dtype=np.float32).reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
            y = np.asarray(labels, dtype=np.int64)
            result[split] = (x, y)

    if "train" not in result:
        raise ValueError(
            f"No training images found under {root}/train/<emotion>/ -- "
            "see README 'Dataset' section.")
    return result


def class_weights(labels):
    # disgust images are very less in dataset, so give more weight to rare classes
    counts = np.bincount(labels, minlength=len(EMOTIONS)).astype(np.float64)
    total = counts.sum()
    weights = {}
    for index, count in enumerate(counts):
        if count:
            weights[index] = float(total / (len(EMOTIONS) * count))
        else:
            weights[index] = 0.0
    return weights


def confusion_matrix(y_true, y_pred):
    matrix = np.zeros((len(EMOTIONS), len(EMOTIONS)), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def build_mini_xception(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 1), num_classes=len(EMOTIONS)):
    # mini XCEPTION type CNN model
    # first two normal conv layers, then separable conv blocks
    # separable conv means less parameters, training will be faster
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Install requirements.txt "
            "(Python 3.11 recommended) before training.") from exc

    inputs = keras.Input(shape=input_shape)

    # small augmentation so model doesn't overfit easily
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.1)(x)

    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    # residual blocks, filters increase 64 -> 128 -> 256 -> 512
    for filters in (64, 128, 256, 512):
        residual = layers.Conv2D(filters, (1, 1), strides=(2, 2),
                                 padding="same", use_bias=False)(x)
        residual = layers.BatchNormalization()(residual)

        x = layers.SeparableConv2D(filters, (3, 3), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(filters, (3, 3), padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding="same")(x)
        x = layers.add([x, residual])

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="emotion")(x)
    return keras.Model(inputs, outputs, name="mini_xception_emotion")


def train_model(splits, output_dir, epochs=60, batch_size=64, learning_rate=1e-3, seed=42):
    # train model, check accuracy on test data, save model and metrics
    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. Install requirements.txt "
            "(Python 3.11 recommended) before training.") from exc

    tf.random.set_seed(seed)
    np.random.seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = splits["train"]
    if "validation" in splits:
        x_val, y_val = splits["validation"]
    else:
        # no validation data given, take 15% from train itself
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(x_train))
        cut = int(len(order) * 0.85)
        train_idx, val_idx = order[:cut], order[cut:]
        x_val, y_val = x_train[val_idx], y_train[val_idx]
        x_train, y_train = x_train[train_idx], y_train[train_idx]

    model = build_mini_xception()
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        # save best model based on validation accuracy
        keras.callbacks.ModelCheckpoint(
            str(output_dir / "emotion_model.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1),
        # stop training if accuracy not improving for 10 epochs
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]

    history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                        epochs=epochs, batch_size=batch_size,
                        class_weight=class_weights(y_train),
                        callbacks=callbacks, verbose=2)

    metrics = {
        "emotions": list(EMOTIONS),
        "train_samples": int(len(x_train)),
        "validation_samples": int(len(x_val)),
        "epochs_run": int(len(history.history["loss"])),
        "best_validation_accuracy": float(max(history.history["val_accuracy"])),
    }

    # final checking on test data
    if "test" in splits:
        x_test, y_test = splits["test"]
        probabilities = model.predict(x_test, verbose=0)
        y_pred = np.argmax(probabilities, axis=1)
        metrics["test_samples"] = int(len(x_test))
        metrics["test_accuracy"] = float(np.mean(y_pred == y_test))

        matrix = confusion_matrix(y_test, y_pred)
        metrics["confusion_matrix_rows_true_cols_pred"] = matrix.tolist()

        per_class = {}
        for i, name in enumerate(EMOTIONS):
            support = int(matrix[i].sum())
            if support:
                acc = float(matrix[i, i] / support)
            else:
                acc = None
            per_class[name] = {"support": support, "accuracy": acc}
        metrics["per_class"] = per_class

    # save labels and metrics in json files for later use
    (output_dir / "labels.json").write_text(
        json.dumps({"emotions": list(EMOTIONS)}, indent=2), encoding="utf-8")
    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")

    if not (output_dir / "emotion_model.keras").is_file():
        model.save(str(output_dir / "emotion_model.keras"))
    return metrics
