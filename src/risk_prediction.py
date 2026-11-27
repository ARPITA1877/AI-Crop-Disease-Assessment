"""Module C - environmental / plant-health risk estimation.

Only a Random Forest trained on YOUR tabular data (for example
crop_disease_multimodal_20k_records.csv) is used. `train_models.py risk` records the
feature list, the target and honest held-out metrics in risk_meta.json, and this module
builds its input form from that file. There is no hand-written scoring formula.
"""
import json
import math
import threading
from pathlib import Path

from . import config
from .errors import InputError, ModelUnavailable
from .recommendations import risk_advice

MODEL_FILE = "risk_model.joblib"
META_FILE = "risk_meta.json"

HOW_TO_FIX = (
    "To enable this module, train a model on your tabular dataset: "
    "'python train_models.py inspect --csv <file>' to see the columns, then "
    "'python train_models.py risk --csv <file> --target <column>'. See dataset/README.md."
)

LIMITATIONS = [
    "This is a statistical association learned from the training table; it does not prove or detect presymptomatic infection.",
    "Accuracy was measured on a held-out part of the same dataset and has not been validated in the field.",
    "Predictions for conditions far outside the training ranges are unreliable.",
    "Feature importances are global properties of the model, not an explanation of this single prediction.",
]


class RiskPredictor:
    def __init__(self, model_dir=None):
        self.model_dir = Path(model_dir) if model_dir else config.MODELS_DIR / "risk_model"
        self._pipeline = None
        self._meta = None
        self._error = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._pipeline is not None:
                return True
            model_file = self.model_dir / MODEL_FILE
            meta_file = self.model_dir / META_FILE
            if not model_file.is_file() or not meta_file.is_file():
                self._error = "No trained risk model was found in models/risk_model/. " + HOW_TO_FIX
                return False
            try:
                import joblib
                self._pipeline = joblib.load(model_file)
                self._meta = json.loads(meta_file.read_text(encoding="utf-8"))
                self._error = None
                return True
            except Exception as exc:  # noqa: BLE001
                self._pipeline, self._meta = None, None
                self._error = f"The risk model could not be loaded: {exc}"
                return False

    def status(self):
        ok = self.load()
        return {"available": ok, "message": "Model loaded." if ok else self._error,
                "model_dir": "models/risk_model/", "meta": self._meta if ok else None}

    # ------------------------------------------------------------------ inference
    def _build_row(self, values):
        import pandas as pd

        meta = self._meta
        errors, warnings, row = [], [], {}
        for feat in meta["numeric_features"]:
            name = feat["name"]
            raw = values.get(name)
            if raw is None or str(raw).strip() == "":
                errors.append(f"'{name}' is required.")
                continue
            try:
                num = float(raw)
                if not math.isfinite(num):
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f"'{name}' must be a number.")
                continue
            row[name] = num
            lo, hi = feat.get("min"), feat.get("max")
            if lo is not None and hi is not None and not (lo <= num <= hi):
                warnings.append(f"'{name}' = {num:g} is outside the range seen in training "
                                f"({lo:g} to {hi:g}); the estimate may be unreliable.")
        for feat in meta["categorical_features"]:
            name = feat["name"]
            raw = values.get(name)
            if raw is None or str(raw).strip() == "":
                errors.append(f"'{name}' is required.")
                continue
            if str(raw) not in feat["categories"]:
                errors.append(f"'{name}' must be one of: {', '.join(feat['categories'])}.")
                continue
            row[name] = str(raw)
        if errors:
            raise InputError(" ".join(errors))
        columns = [f["name"] for f in meta["numeric_features"]] + \
                  [f["name"] for f in meta["categorical_features"]]
        return pd.DataFrame([row], columns=columns), warnings

    def predict(self, values):
        if not self.load():
            raise ModelUnavailable(self._error)
        frame, warnings = self._build_row(values or {})
        meta = self._meta
        result = {
            "task": meta["task"],
            "target": meta["target"],
            "algorithm": meta.get("algorithm", "Random Forest"),
            "warnings": warnings,
            "limitations": LIMITATIONS,
            "model_metrics": meta.get("metrics"),
            "trained_on": meta.get("trained_on"),
        }
        if meta["task"] == "classification":
            proba = self._pipeline.predict_proba(frame)[0]
            classes = [str(c) for c in self._pipeline.classes_]
            best = int(proba.argmax())
            result["category"] = classes[best]
            result["confidence"] = round(float(proba[best]) * 100, 2)
            result["probabilities"] = sorted(
                ({"class": c, "probability": round(float(p) * 100, 2)} for c, p in zip(classes, proba)),
                key=lambda d: -d["probability"])
            result["advice"] = risk_advice(classes[best])
        else:
            value = float(self._pipeline.predict(frame)[0])
            result["score"] = round(value, 3)
            result["advice"] = risk_advice("")
        entered = frame.iloc[0].to_dict()
        result["factors"] = [
            {"feature": f["feature"], "importance": round(f["importance"] * 100, 1),
             "your_value": entered.get(f["feature"])}
            for f in meta.get("feature_importances", [])[:8]
        ]
        return result
