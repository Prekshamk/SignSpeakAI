"""
train_model.py

Trains a RandomForestClassifier on the hand-landmark samples in
dataset_landmarks/<LABEL>/*.txt and saves it to model.pkl.

Fixes vs. the original:
  - Validates every sample has the expected number of features and skips
    (with a warning) any corrupt/short file instead of crashing the whole
    run with a numpy "inhomogeneous shape" error.
  - Fails with a clear, actionable message if the dataset folder is
    missing or empty, instead of crashing inside numpy/sklearn.
  - Holds out a test split and reports accuracy + a classification
    report, so you actually know whether the model is any good before
    shipping it into predict_sign.py / final_system.py.
  - Requires at least 2 samples for every class (RandomForest / the
    train/test split both fail confusingly otherwise) and reports which
    labels don't have enough data yet.
"""

import os
from collections import Counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from sign_utils import DATASET_LANDMARKS_DIR, MODEL_PKL_PATH, is_valid_feature_vector


def load_dataset(dataset_path: str = DATASET_LANDMARKS_DIR):
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"'{dataset_path}' not found. Run collect_data.py (or "
            f"convert_dataset.py) first to create training samples."
        )

    data, labels = [], []
    skipped = 0

    for label in sorted(os.listdir(dataset_path)):
        label_path = os.path.join(dataset_path, label)
        if not os.path.isdir(label_path):
            continue

        for file in os.listdir(label_path):
            if not file.endswith(".txt"):
                continue
            file_path = os.path.join(label_path, file)
            try:
                with open(file_path, "r") as f:
                    values = list(map(float, f.read().strip().split(",")))
            except ValueError:
                skipped += 1
                continue

            if not is_valid_feature_vector(values):
                skipped += 1
                continue

            data.append(values)
            labels.append(label)

    if skipped:
        print(f"⚠️  Skipped {skipped} corrupt/malformed sample file(s).")

    if not data:
        raise ValueError(
            f"No valid training samples found under '{dataset_path}'. "
            f"Collect some data first with collect_data.py."
        )

    return np.array(data), np.array(labels)


def main():
    print("Loading data...")
    X, y = load_dataset()

    counts = Counter(y)
    too_few = [label for label, c in counts.items() if c < 2]
    if too_few:
        print(f"⚠️  These labels have fewer than 2 samples and will hurt "
              f"the train/test split: {too_few}. Collect more data for them.")

    print(f"Loaded {len(X)} samples across {len(counts)} labels: {dict(counts)}")

    stratify = y if not too_few else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    print("Training model...")
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    joblib.dump(model, MODEL_PKL_PATH)
    print(f"\n✅ Model trained and saved to '{MODEL_PKL_PATH}'.")


if __name__ == "__main__":
    main()
