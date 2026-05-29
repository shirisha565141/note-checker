"""Train a fake/real currency note classifier and save it as model.pkl."""
import os
import glob
import pickle

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from app import extract_features  # reuse the same feature extractor

DATASET_DIR = "dataset"
CLASSES = ["real", "fake"]
IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
MODEL_PATH = "model.pkl"


def load_dataset():
    X, y = [], []
    for label in CLASSES:
        folder = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(folder):
            print(f"[warn] Missing folder: {folder}")
            continue
        files = []
        for ext in IMAGE_EXTS:
            files.extend(glob.glob(os.path.join(folder, ext)))
            files.extend(glob.glob(os.path.join(folder, ext.upper())))
        print(f"[info] {label}: {len(files)} images")
        for path in files:
            image = cv2.imread(path)
            if image is None:
                print(f"[warn] Could not read {path}")
                continue
            X.append(extract_features(image))
            y.append(label)
    return np.array(X), np.array(y)


def main():
    print("[info] Loading dataset...")
    X, y = load_dataset()

    if len(X) == 0:
        raise SystemExit(
            "No training images found. Add images to dataset/real and dataset/fake."
        )
    if len(set(y)) < 2:
        raise SystemExit("Need images in BOTH dataset/real and dataset/fake to train.")

    print(f"[info] Total samples: {len(X)}  Feature dim: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[info] Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print(f"[info] Test accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"[done] Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
