"""Automated tests. Run from the project folder with:

    python -m unittest discover -s tests -v

Models are trained on SYNTHETIC data (tests/synthetic.py) purely to check the plumbing.
The TensorFlow code path cannot run unless TensorFlow is installed; the classifier's
output handling is tested with a stand-in model object instead.
"""
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import synthetic  # noqa: E402
import train_models  # noqa: E402
from app import create_app  # noqa: E402
from src.recommendations import get_info, parse_label  # noqa: E402


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def upload(client, url, data, name="leaf.png"):
    return client.post(url, data={"image": (io.BytesIO(data), name)}, content_type="multipart/form-data")


class FakeKerasModel:
    """Stands in for a Keras model: 3 classes, always prefers class 1."""
    output_shape = (None, 3)
    input_shape = (None, 224, 224, 3)

    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 224, 224, 3)
        return np.array([[0.1, 0.7, 0.2]], dtype=np.float32)


class BaseCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.models = self.tmp / "models"
        for sub in ("disease_model", "severity_model", "risk_model"):
            (self.models / sub).mkdir(parents=True)
        self.app = create_app({"MODELS_DIR": self.models, "OUTPUTS_DIR": self.tmp / "outputs"})
        self.app.testing = True
        self.client = self.app.test_client()
        self.svc = self.app.extensions["services"]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class PageTests(BaseCase):
    def test_all_pages_render(self):
        for path in ("/", "/detection", "/severity", "/risk", "/results", "/about", "/model-info", "/developer"):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200, path)
            self.assertIn(b"<html", resp.data, path)

    def test_static_assets(self):
        for path in ("/static/css/style.css", "/static/js/main.js", "/static/images/leaf.svg"):
            self.assertEqual(self.client.get(path).status_code, 200, path)

    def test_unknown_page_and_api(self):
        self.assertEqual(self.client.get("/nope").status_code, 404)
        resp = self.client.get("/api/nope")
        self.assertEqual(resp.status_code, 404)
        self.assertFalse(resp.get_json()["ok"])

    def test_status_endpoint_reports_missing_models(self):
        data = self.client.get("/api/status").get_json()
        for key in ("detection", "severity", "risk"):
            self.assertFalse(data[key]["available"], key)
            self.assertTrue(data[key]["message"])


class DetectionTests(BaseCase):
    def good_image(self):
        return png_bytes(np.full((64, 64, 3), 120, dtype=np.uint8))

    def test_no_file(self):
        resp = self.client.post("/api/detect", data={}, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["code"], "invalid_image")

    def test_text_file_renamed_to_jpg(self):
        resp = upload(self.client, "/api/detect", b"this is not an image", "fake.jpg")
        self.assertEqual(resp.status_code, 400)
        self.assertIn("not a valid image", resp.get_json()["error"])

    def test_wrong_extension(self):
        resp = upload(self.client, "/api/detect", self.good_image(), "doc.pdf")
        self.assertEqual(resp.status_code, 400)

    def test_tiny_image(self):
        resp = upload(self.client, "/api/detect", png_bytes(np.zeros((8, 8, 3), dtype=np.uint8)))
        self.assertEqual(resp.status_code, 400)
        self.assertIn("too small", resp.get_json()["error"])

    def test_oversized_upload(self):
        resp = upload(self.client, "/api/detect", b"0" * (9 * 1024 * 1024))
        self.assertEqual(resp.status_code, 413)
        self.assertEqual(resp.get_json()["code"], "file_too_large")

    def test_valid_image_without_model_is_503_not_fake_result(self):
        resp = upload(self.client, "/api/detect", self.good_image())
        self.assertEqual(resp.status_code, 503)
        body = resp.get_json()
        self.assertEqual(body["code"], "model_unavailable")
        self.assertNotIn("confidence", body)

    def test_missing_class_names_file(self):
        (self.models / "disease_model" / "model.keras").write_bytes(b"not a real model")
        status = self.svc.detector.status()
        self.assertFalse(status["available"])
        self.assertIn("class_names.json", status["message"])

    def test_corrupt_model_file_is_handled(self):
        (self.models / "disease_model" / "model.keras").write_bytes(b"not a real model")
        (self.models / "disease_model" / "class_names.json").write_text('["A___x","B___healthy","C___y"]')
        resp = upload(self.client, "/api/detect", self.good_image())
        self.assertEqual(resp.status_code, 503)  # TensorFlow missing or file unreadable - either way, graceful

    def test_prediction_output_with_stand_in_model(self):
        det = self.svc.detector
        det._model = FakeKerasModel()
        det._class_names = ["Tomato___Late_blight", "Apple___healthy", "Corn_(maize)___Common_rust_"]
        resp = upload(self.client, "/api/detect", self.good_image())
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["crop"], "Apple")
        self.assertTrue(body["is_healthy"])
        self.assertAlmostEqual(body["confidence"], 70.0, places=1)
        self.assertFalse(body["low_confidence"])
        self.assertEqual(len(body["top_predictions"]), 3)
        self.assertGreaterEqual(body["top_predictions"][0]["confidence"], body["top_predictions"][1]["confidence"])
        self.assertIn("not a measurement", body["scope_note"])

    def test_label_parsing_and_info(self):
        self.assertEqual(parse_label("Tomato___Late_blight"), ("Tomato", "Late blight"))
        self.assertEqual(parse_label("Corn_(maize)___Common_rust_"), ("Corn (maize)", "Common rust"))
        self.assertEqual(parse_label("Tomato leaf late blight")[0], "Tomato")
        self.assertIn("Late blight", get_info("Tomato___Late_blight")["name"])
        self.assertTrue(get_info("Pepper___healthy")["matched"])
        self.assertFalse(get_info("Zzz___Unknown_thing")["matched"])


class SeverityTests(BaseCase):
    def test_unavailable_without_model(self):
        img, _ = synthetic.make_leaf_image(1, 0.1)
        resp = upload(self.client, "/api/severity", png_bytes(img))
        self.assertEqual(resp.status_code, 503)
        self.assertNotIn("severity_percent", resp.get_json())

    def test_train_then_predict(self):
        data_dir = synthetic.write_severity_dataset(self.tmp / "sev", n=16)
        meta = train_models.train_severity(data_dir, self.models / "severity_model", note="synthetic test data")
        self.assertEqual(meta["n_images"], 16)
        self.assertEqual(meta["n_test_images"], 3)
        self.assertTrue(self.svc.severity.status()["available"])

        small, _ = synthetic.make_leaf_image(101, 0.03)
        large, _ = synthetic.make_leaf_image(102, 0.35)
        r_small = upload(self.client, "/api/severity", png_bytes(small))
        r_large = upload(self.client, "/api/severity", png_bytes(large))
        self.assertEqual(r_small.status_code, 200)
        self.assertEqual(r_large.status_code, 200)
        s, l = r_small.get_json(), r_large.get_json()
        self.assertTrue(0 <= s["severity_percent"] <= 100)
        self.assertGreater(l["severity_percent"], s["severity_percent"] + 10)
        self.assertTrue(l["overlay"].startswith("data:image/png;base64,"))
        self.assertIn(l["category"], {"Negligible", "Low", "Moderate", "High", "Very high"})

    def test_blank_image_has_no_leaf(self):
        data_dir = synthetic.write_severity_dataset(self.tmp / "sev", n=10)
        train_models.train_severity(data_dir, self.models / "severity_model")
        blank = png_bytes(np.full((160, 160, 3), 205, dtype=np.uint8))
        resp = upload(self.client, "/api/severity", blank)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("No leaf", resp.get_json()["error"])

    def test_too_few_pairs_rejected(self):
        data_dir = synthetic.write_severity_dataset(self.tmp / "sev", n=3)
        with self.assertRaises(SystemExit):
            train_models.train_severity(data_dir, self.models / "severity_model")


class RiskTests(BaseCase):
    VALID = {"average_temperature": 28, "relative_humidity": 90, "leaf_wetness_hours": 12,
             "rainfall_mm": 10, "soil_moisture": 40, "leaf_health_indicator": 0.3, "crop": "Tomato"}

    def train(self):
        csv = synthetic.write_risk_csv(self.tmp / "risk.csv")
        return train_models.train_risk(csv, "risk_category", self.models / "risk_model")

    def test_unavailable_without_model(self):
        resp = self.client.post("/api/risk", json=self.VALID)
        self.assertEqual(resp.status_code, 503)
        self.assertNotIn("category", resp.get_json())

    def test_train_and_predict(self):
        meta = self.train()
        self.assertEqual(meta["task"], "classification")
        self.assertNotIn("record_id", [f["name"] for f in meta["categorical_features"]])  # ID column skipped
        self.assertGreater(meta["metrics"]["accuracy"], 0.5)
        resp = self.client.post("/api/risk", json=self.VALID)
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertIn(body["category"], {"Low", "Medium", "High"})
        self.assertAlmostEqual(sum(p["probability"] for p in body["probabilities"]), 100.0, delta=0.5)
        self.assertTrue(body["factors"])
        self.assertTrue(body["limitations"])

   
    def test_form_page_uses_environmental_observation_form(self):
        html = self.client.get("/risk").get_data(as_text=True)
        self.assertIn('id="environment-form"', html)
        self.assertIn('name="temperature"', html)
        self.assertIn('name="humidity"', html)
        self.assertIn('name="wetness"', html)
        self.assertIn('name="rainfall"', html)
        self.assertIn('name="moisture"', html)
        self.assertIn("Research limitation", html)
        self.assertIn("does not predict infection", html)

    def test_missing_inputs(self):
        self.train()
        partial = dict(self.VALID)
        del partial["relative_humidity"]
        resp = self.client.post("/api/risk", json=partial)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("relative_humidity", resp.get_json()["error"])
        self.assertEqual(self.client.post("/api/risk", json={}).status_code, 400)

    def test_invalid_values(self):
        self.train()
        bad = dict(self.VALID, average_temperature="hot")
        self.assertEqual(self.client.post("/api/risk", json=bad).status_code, 400)
        bad = dict(self.VALID, crop="Banana")
        self.assertEqual(self.client.post("/api/risk", json=bad).status_code, 400)

    def test_out_of_range_warns(self):
        self.train()
        resp = self.client.post("/api/risk", json=dict(self.VALID, average_temperature=80))
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.get_json()["warnings"])

    def test_unknown_target_column(self):
        csv = synthetic.write_risk_csv(self.tmp / "risk.csv")
        with self.assertRaises(SystemExit):
            train_models.train_risk(csv, "does_not_exist", self.models / "risk_model")

    def test_regression_task(self):
        import pandas as pd
        csv = synthetic.write_risk_csv(self.tmp / "risk.csv")
        df = pd.read_csv(csv)
        df["risk_score"] = df.relative_humidity / 100 + df.leaf_wetness_hours / 18
        df.drop(columns=["risk_category"]).to_csv(csv, index=False)
        meta = train_models.train_risk(csv, "risk_score", self.models / "risk_model")
        self.assertEqual(meta["task"], "regression")
        resp = self.client.post("/api/risk", json=self.VALID)
        self.assertEqual(resp.status_code, 200)
        self.assertIn("score", resp.get_json())


class HistoryTests(BaseCase):
    def test_history_and_dashboard(self):
        self.svc.detector._model = FakeKerasModel()
        self.svc.detector._class_names = ["Tomato___Late_blight", "Apple___healthy", "Corn___Rust"]
        img = png_bytes(np.full((64, 64, 3), 90, dtype=np.uint8))
        for _ in range(2):
            self.assertEqual(upload(self.client, "/api/detect", img).status_code, 200)
        self.assertEqual(self.svc.db.counts()["detection"], 2)
        page = self.client.get("/results")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Apple - healthy", page.data)
        chart = self.client.get("/outputs/charts/analyses_by_module.png")
        self.assertEqual(chart.status_code, 200)
        self.assertTrue(chart.data.startswith(b"\x89PNG"))
        self.assertEqual(self.client.post("/api/history/clear").status_code, 200)
        self.assertEqual(self.svc.db.counts()["detection"], 0)


if __name__ == "__main__":
    unittest.main()
