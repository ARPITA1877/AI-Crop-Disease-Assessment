
"""Module A - crop disease classification.

Supports:
1. TensorFlow/Keras models.
2. Scikit-learn Linear SVM tomato classifier.

The scikit-learn model uses the same 485 image features as its
training script. Its displayed scores are relative scores, not
calibrated probabilities.
"""

import json
import threading
from pathlib import Path

import cv2
import joblib
import numpy as np

from . import config
from . import image_processing as ip
from .errors import ModelUnavailable
from .recommendations import get_info, is_healthy, parse_label

MODEL_FILENAMES = (
    "model.keras",
    "model.h5",
    "disease_model.keras",
    "disease_model.h5",
)

HOW_TO_FIX = (
    "No compatible trained disease model was found in models/disease_model/. "
    "Check that the model and its class-name JSON file are present."
)


def extract_sklearn_features(pil_image):
    """Extract exactly the same 485 features used during training."""

    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)

    # cv2.imread used BGR during training.
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    image = cv2.resize(image, (64, 64))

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
                features.extend(np.mean(patch, axis=(0, 1)))
                features.extend(np.std(patch, axis=(0, 1)))

    # Texture features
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

    result = np.asarray(features, dtype=np.float32)

    if result.shape[0] != 485:
        raise ValueError(
            f"Expected 485 features, received {result.shape[0]}"
        )

    return result.reshape(1, -1)


class DiseaseDetector:

    def __init__(self, model_dir=None):
        self.model_dir = (
            Path(model_dir)
            if model_dir
            else config.MODELS_DIR / "disease_model"
        )

        self._model = None
        self._class_names = None
        self._input_size = (224, 224)
        self._error = None
        self._backend = None
        self._lock = threading.Lock()

    def _find_model_file(self):
        for name in MODEL_FILENAMES:
            candidate = self.model_dir / name
            if candidate.is_file():
                return candidate
        return None

    def load(self):
        """Load the available classifier without inventing predictions."""

        with self._lock:
            if self._model is not None:
                return True

            sklearn_model = self.model_dir / "model_sklearn.joblib"
            sklearn_names = (
                self.model_dir / "class_names_sklearn.json"
            )

            keras_model = self._find_model_file()

            # Prefer the available scikit-learn model.
            if sklearn_model.is_file() and sklearn_names.is_file():
                try:
                    names = json.loads(
                        sklearn_names.read_text(encoding="utf-8")
                    )

                    if not isinstance(names, list) or not names:
                        raise ValueError(
                            "Class names must be a non-empty list."
                        )

                    model = joblib.load(sklearn_model)

                    if not hasattr(model, "decision_function"):
                        raise ValueError(
                            "The scikit-learn model is incompatible."
                        )

                    if len(names) != len(model.classes_):
                        raise ValueError(
                            "Model class count does not match class names."
                        )

                    self._model = model
                    self._class_names = [str(n) for n in names]
                    self._backend = "scikit-learn Linear SVM"
                    self._error = None
                    return True

                except Exception as exc:
                    self._error = (
                        f"Could not load scikit-learn model: {exc}"
                    )
                    return False

            # Fall back to an existing Keras model if available.
            if keras_model is not None:
                names_file = self.model_dir / "class_names.json"

                if not names_file.is_file():
                    self._error = (
                        "class_names.json is missing next to the Keras model."
                    )
                    return False

                try:
                    names = json.loads(
                        names_file.read_text(encoding="utf-8")
                    )

                    if not isinstance(names, list) or not names:
                        raise ValueError(
                            "class_names.json must contain a non-empty list."
                        )

                    import tensorflow as tf

                    model = tf.keras.models.load_model(
                        str(keras_model), compile=False
                    )

                    n_out = int(model.output_shape[-1])

                    if n_out != len(names):
                        raise ValueError(
                            "Model output count does not match class names."
                        )

                    try:
                        shape = model.input_shape
                        self._input_size = (
                            int(shape[1]), int(shape[2])
                        )
                    except Exception:
                        self._input_size = (224, 224)

                    self._model = model
                    self._class_names = [str(n) for n in names]
                    self._backend = "TensorFlow/Keras"
                    self._error = None
                    return True

                except Exception as exc:
                    self._error = (
                        f"Could not load Keras model: {exc}"
                    )
                    return False

            self._error = HOW_TO_FIX
            return False

    def status(self):
        ok = self.load()

        info = {
            "available": ok,
            "message": (
                "Model loaded successfully."
                if ok else self._error
            ),
            "model_dir": "models/disease_model/",
            "classes": None,
            "crops": [],
            "metrics": None,
        }

        metrics_file = self.model_dir / "metrics_sklearn.json"

        if not metrics_file.is_file():
            metrics_file = self.model_dir / "metrics.json"

        if metrics_file.is_file():
            try:
                info["metrics"] = json.loads(
                    metrics_file.read_text(encoding="utf-8")
                )
            except Exception:
                info["metrics"] = None

        if ok:
            info["classes"] = len(self._class_names)
            info["crops"] = sorted({
                parse_label(n)[0] for n in self._class_names
            })
            info["backend"] = self._backend

            if self._backend == "TensorFlow/Keras":
                info["input_size"] = list(self._input_size)

            if self._backend == "scikit-learn Linear SVM":
                info["score_type"] = (
                    "Relative score; not a calibrated probability."
                )

        return info

    def predict(self, pil_image, top_k=3):

        if not self.load():
            raise ModelUnavailable(self._error)

        if self._backend == "scikit-learn Linear SVM":

            features = extract_sklearn_features(pil_image)

            scores = np.asarray(
                self._model.decision_function(features)
            ).reshape(-1)

            # Convert decision scores to relative ranking scores.
            exp_scores = np.exp(scores - np.max(scores))
            relative_scores = exp_scores / exp_scores.sum()

            order = np.argsort(relative_scores)[::-1][
                :max(1, min(top_k, len(self._class_names)))
            ]

            top = []

            for idx in order:
                label = self._class_names[int(idx)]
                crop, disease = parse_label(label)

                top.append({
                    "label": label,
                    "crop": crop,
                    "disease": disease,
                    "confidence": round(
                        float(relative_scores[idx]) * 100, 2
                    ),
                })

            best = top[0]

            return {
                "label": best["label"],
                "crop": best["crop"],
                "disease": best["disease"],
                "is_healthy": is_healthy(best["label"]),
                "confidence": best["confidence"],
                "confidence_type": "relative_score_not_probability",
                "low_confidence": False,
                "low_confidence_threshold": None,
                "top_predictions": top,
                "info": get_info(best["label"]),
                "scope_note": (
                    "Tomato disease classification using a "
                    "scikit-learn Linear SVM and handcrafted image "
                    "features. Displayed scores are relative ranking "
                    "scores, not calibrated probabilities. This model "
                    "has only been trained on five tomato classes. "
                    "It does not measure disease severity or "
                    "environmental risk."
                ),
            }

        # Original TensorFlow/Keras prediction path.
        batch = ip.resize_for_model(pil_image, self._input_size)

        probs = np.asarray(
            self._model.predict(batch, verbose=0)
        )[0].astype(np.float64)

        if probs.min() < 0 or abs(probs.sum() - 1.0) > 1e-3:
            e = np.exp(probs - probs.max())
            probs = e / e.sum()

        order = np.argsort(probs)[::-1][:top_k]
        top = []

        for idx in order:
            label = self._class_names[int(idx)]
            crop, disease = parse_label(label)

            top.append({
                "label": label,
                "crop": crop,
                "disease": disease,
                "confidence": round(float(probs[idx]) * 100, 2),
            })

        best = top[0]
        confidence = float(probs[order[0]])

        return {
            "label": best["label"],
            "crop": best["crop"],
            "disease": best["disease"],
            "is_healthy": is_healthy(best["label"]),
            "confidence": best["confidence"],
            "low_confidence": (
                confidence < config.LOW_CONFIDENCE_THRESHOLD
            ),
            "low_confidence_threshold": (
                config.LOW_CONFIDENCE_THRESHOLD * 100
            ),
            "top_predictions": top,
            "info": get_info(best["label"]),
            "scope_note": (
                "This is an image-based classification only. "
                "It is not a measurement of severity and not "
                "an environmental risk estimate."
            ),
        }
