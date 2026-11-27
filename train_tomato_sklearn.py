
import os
import json
import cv2
import joblib
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

DATA_DIR = Path("dataset/PlantVillage_Tomato")
OUTPUT_DIR = Path("models/disease_model")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (64, 64)
MAX_PER_CLASS = 1000
RANDOM_STATE = 42

def extract_features(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    features = []

    # Colour histograms
    for img in (image, hsv, lab):
        for channel in cv2.split(img):
            hist = cv2.calcHist(
                [channel], [0], None, [32], [0, 256]
            )
            hist = cv2.normalize(hist, hist).flatten()
            features.extend(hist)

    # Spatial colour information
    for img in (image, hsv):
        for y in range(4):
            for x in range(4):
                patch = img[
                    y * 16:(y + 1) * 16,
                    x * 16:(x + 1) * 16
                ]
                features.extend(
                    np.mean(patch, axis=(0, 1))
                )
                features.extend(
                    np.std(patch, axis=(0, 1))
                )

    # Texture using grayscale gradients
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    features.extend([
        np.mean(gray),
        np.std(gray),
        np.mean(np.abs(gx)),
        np.mean(np.abs(gy)),
        np.mean(np.sqrt(gx ** 2 + gy ** 2))
    ])

    return np.asarray(features, dtype=np.float32)


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(DATA_DIR)

    class_dirs = sorted(
        p for p in DATA_DIR.iterdir() if p.is_dir()
    )

    X = []
    y = []
    class_names = []

    print("Reading tomato images...")

    for class_index, folder in enumerate(class_dirs):
        class_names.append(folder.name)

        image_paths = sorted([
            p for p in folder.rglob("*")
            if p.suffix.lower() in
            (".jpg", ".jpeg", ".png", ".bmp")
        ])

        image_paths = image_paths[:MAX_PER_CLASS]
        count = 0

        for path in image_paths:
            features = extract_features(path)

            if features is not None:
                X.append(features)
                y.append(class_index)
                count += 1

        print(f"{folder.name}: {count} images")

    if len(X) == 0 or len(class_names) < 2:
        raise RuntimeError("Not enough images or classes.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    print("\nTotal images:", len(y))
    print("Feature count:", X.shape[1])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining Linear SVM classifier...")
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=1.0,
            random_state=RANDOM_STATE,
            max_iter=5000
        )
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )

    report = classification_report(
        y_test,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    metrics = {
        "model": "Linear SVM with handcrafted image features",
        "dataset": str(DATA_DIR),
        "classes": class_names,
        "total_images": int(len(y)),
        "training_images": int(len(y_train)),
        "test_images": int(len(y_test)),
        "image_size": list(IMAGE_SIZE),
        "feature_count": int(X.shape[1]),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
        "random_state": RANDOM_STATE
    }

    joblib.dump(
        model, OUTPUT_DIR / "model_sklearn.joblib"
    )

    with open(
        OUTPUT_DIR / "class_names_sklearn.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(class_names, f, indent=2)

    with open(
        OUTPUT_DIR / "metrics_sklearn.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=2)

    print("\n========== TEST RESULTS ==========")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1, 4))
    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    ))

    print("\nModel saved in:", OUTPUT_DIR)
    print("Training completed.")


if __name__ == "__main__":
    main()
