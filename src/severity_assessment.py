"""Module B - disease severity as measured lesion area.

Method
------
A pixel classifier (Random Forest on colour features) is trained from YOUR annotated
images and masks (e.g. the apple dataset with CVAT masks) by `train_models.py severity`.
At run time each pixel of the uploaded leaf image is labelled background / healthy leaf /
lesion, the label map is lightly smoothed with a median filter, and

    severity (%) = lesion pixels / (leaf pixels + lesion pixels) x 100

If no trained model is present this module reports "unavailable". It does not fall back
to a made-up or unvalidated estimate.
"""
import json
import threading
from pathlib import Path

import cv2
import numpy as np

from . import config
from . import image_processing as ip
from .errors import ImageError, ModelUnavailable
from .recommendations import severity_advice

MODEL_FILE = "pixel_model.joblib"
META_FILE = "severity_meta.json"

HOW_TO_FIX = (
    "To enable this module, train a model from annotated images: put images in "
    "dataset/severity/images/, masks in dataset/severity/masks/, describe the mask colours in "
    "dataset/severity/class_map.json, then run 'python train_models.py severity'. "
    "See dataset/README.md for details."
)

LABEL_BACKGROUND, LABEL_LEAF, LABEL_LESION = 0, 1, 2


def severity_category(percent):
    for upper, name in config.SEVERITY_BANDS:
        if percent < upper:
            return name
    return config.SEVERITY_BANDS[-1][1]


def segment(rgb, classifier):
    """Return a (H, W) uint8 label map: 0 background, 1 leaf, 2 lesion."""
    h, w = rgb.shape[:2]
    labels = classifier.predict(ip.pixel_features(rgb)).astype(np.uint8).reshape(h, w)
    return cv2.medianBlur(labels, 5)


def severity_from_labels(labels):
    lesion = int(np.count_nonzero(labels == LABEL_LESION))
    leaf = int(np.count_nonzero(labels == LABEL_LEAF))
    total_leaf = lesion + leaf
    percent = 100.0 * lesion / total_leaf if total_leaf else 0.0
    return percent, lesion, leaf


class SeverityAssessor:
    def __init__(self, model_dir=None):
        self.model_dir = Path(model_dir) if model_dir else config.MODELS_DIR / "severity_model"
        self._clf = None
        self._meta = None
        self._error = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._clf is not None:
                return True
            model_file = self.model_dir / MODEL_FILE
            meta_file = self.model_dir / META_FILE
            if not model_file.is_file() or not meta_file.is_file():
                self._error = "No trained severity model was found in models/severity_model/. " + HOW_TO_FIX
                return False
            try:
                import joblib
                self._clf = joblib.load(model_file)
                self._meta = json.loads(meta_file.read_text(encoding="utf-8"))
                self._error = None
                return True
            except Exception as exc:  # noqa: BLE001
                self._clf, self._meta = None, None
                self._error = f"The severity model could not be loaded: {exc}"
                return False

    def status(self):
        ok = self.load()
        return {"available": ok, "message": "Model loaded." if ok else self._error,
                "model_dir": "models/severity_model/",
                "meta": self._meta if ok else None}

    def predict(self, pil_image):
        if not self.load():
            raise ModelUnavailable(self._error)
        max_side = int(self._meta.get("max_side", config.SEVERITY_MAX_SIDE))
        rgb = ip.limit_size(pil_image, max_side)
        labels = segment(rgb, self._clf)
        percent, lesion_px, leaf_px = severity_from_labels(labels)
        if (lesion_px + leaf_px) < 0.02 * labels.size:
            raise ImageError(
                "No leaf could be detected in this image, so severity cannot be measured. "
                "Use a clear photo of a single leaf, ideally on a plain background."
            )
        category = severity_category(percent)
        metrics = (self._meta or {}).get("metrics") or {}
        return {
            "severity_percent": round(percent, 2),
            "category": category,
            "lesion_pixels": lesion_px,
            "leaf_pixels": lesion_px + leaf_px,
            "analysed_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "overlay": ip.to_data_uri(ip.overlay_segmentation(rgb, labels)),
            "advice": severity_advice(category),
            "method": ("Pixel-wise Random Forest segmentation (background / healthy leaf / lesion) "
                       "trained on annotated images; severity = lesion area / total leaf area."),
            "model_info": {
                "n_images": self._meta.get("n_images"),
                "n_test_images": self._meta.get("n_test_images"),
                "note": self._meta.get("note"),
                "heldout_severity_mae_pp": metrics.get("severity_mae_percentage_points"),
                "heldout_lesion_iou": metrics.get("lesion_iou"),
            },
            "caveats": [
                "Severity is measured as projected lesion area on a single leaf image.",
                "The model only knows the crop/lesion types it was trained on; "
                "results on other crops or backgrounds are not validated.",
                "Category bands are an illustrative convention, not a validated scale.",
            ],
        }
