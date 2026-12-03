"""Flask application entry point.

Run with:  python app.py      (or double-click run_project.bat on Windows)
"""
import os
import time
from pathlib import Path
from types import SimpleNamespace

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from src import charts, config
from src import image_processing as ip
from src.database import HistoryDB
from src.disease_detection import DiseaseDetector
from src.errors import ImageError, InputError, ModelUnavailable
from src.risk_prediction import RiskPredictor
from src.severity_assessment import SeverityAssessor

NAV = [
    ("index", "Home"),
    ("detection", "Disease Detection"),
    ("severity", "Severity"),
    ("risk", "Risk"),
    ("results", "Dashboard"),
    ("about", "Research"),
    ("model_info", "Models"),
    ("developer", "Developer"),
]


def _error(message, status, code):
    return jsonify(ok=False, error=message, code=code), status


def create_app(test_config=None):
    cfg = {"MODELS_DIR": config.MODELS_DIR, "OUTPUTS_DIR": config.OUTPUTS_DIR}
    if test_config:
        cfg.update(test_config)
    models_dir = Path(cfg["MODELS_DIR"])
    outputs_dir = Path(cfg["OUTPUTS_DIR"])
    charts_dir = outputs_dir / "charts"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
    app.extensions["services"] = SimpleNamespace(
        detector=DiseaseDetector(models_dir / "disease_model"),
        severity=SeverityAssessor(models_dir / "severity_model"),
        risk=RiskPredictor(models_dir / "risk_model"),
        db=HistoryDB(outputs_dir / "history.db"),
    )
    svc = app.extensions["services"]

    def log_history(module, headline, details):
        try:
            svc.db.add(module, headline, details)
        except Exception:  # history is optional; never break an analysis because of it
            app.logger.exception("Could not save history")

    @app.context_processor
    def inject_globals():
        return {"app_name": config.APP_NAME, "project_title": config.PROJECT_TITLE,
                "nav": NAV, "developer": config.DEVELOPER,
                "max_upload_mb": config.MAX_UPLOAD_MB,
                "allowed_ext": sorted(config.ALLOWED_EXTENSIONS)}

    @app.get("/healthz")
    def healthz():
        return jsonify(status="ok"), 200

    # ---------------------------------------------------------------- pages
    @app.route("/")
    def index():
        return render_template("index.html", status={
            "detection": svc.detector.status(), "severity": svc.severity.status(),
            "risk": svc.risk.status()})

    @app.route("/detection")
    def detection():
        return render_template("detection.html", status=svc.detector.status())

    @app.route("/severity")
    def severity():
        return render_template("severity.html", status=svc.severity.status())

    @app.route("/risk")
    def risk():
        return render_template("risk.html", status=svc.risk.status())

    @app.route("/results")
    def results():
        try:
            chart_list = charts.build(svc.db.recent(500), charts_dir)
        except Exception:
            app.logger.exception("Chart generation failed")
            chart_list = []
        return render_template("results.html", records=svc.db.recent(50), counts=svc.db.counts(),
                               charts=chart_list, stamp=int(time.time()))

    @app.route("/about")
    def about():
        return render_template("about.html", datasets=config.RESEARCH_DATASETS,
                               reported=config.RESEARCH_RESULTS)

    @app.route("/model-info")
    def model_info():
        return render_template("model_info.html", status={
            "detection": svc.detector.status(), "severity": svc.severity.status(),
            "risk": svc.risk.status()}, reported=config.RESEARCH_RESULTS)

    @app.route("/developer")
    def developer():
        return render_template("developer.html")

    @app.route("/outputs/charts/<path:filename>")
    def chart_file(filename):
        return send_from_directory(charts_dir, filename)

    # ---------------------------------------------------------------- API
    @app.get("/api/status")
    def api_status():
        return jsonify(detection=svc.detector.status(), severity=svc.severity.status(),
                       risk=svc.risk.status())

    @app.post("/api/detect")
    def api_detect():
        try:
            image = ip.load_upload(request.files.get("image"))
            result = svc.detector.predict(image)
        except ImageError as exc:
            return _error(str(exc), 400, "invalid_image")
        except ModelUnavailable as exc:
            return _error(str(exc), 503, "model_unavailable")
        except HTTPException:
            raise  # e.g. 413 file too large - handled by the error handlers below
        except Exception:
            app.logger.exception("Detection failed")
            return _error("Unexpected error while analysing the image.", 500, "server_error")
        log_history("detection", f"{result['crop']} - {result['disease']} ({result['confidence']:.1f}%)",
                    {"label": result["label"], "crop": result["crop"],
                     "disease": result["disease"], "confidence": result["confidence"]})
        return jsonify(ok=True, **result)

    @app.post("/api/severity")
    def api_severity():
        try:
            image = ip.load_upload(request.files.get("image"))
            result = svc.severity.predict(image)
        except ImageError as exc:
            return _error(str(exc), 400, "invalid_image")
        except ModelUnavailable as exc:
            return _error(str(exc), 503, "model_unavailable")
        except HTTPException:
            raise
        except Exception:
            app.logger.exception("Severity assessment failed")
            return _error("Unexpected error while analysing the image.", 500, "server_error")
        log_history("severity", f"{result['severity_percent']:.1f}% lesion area ({result['category']})",
                    {"severity_percent": result["severity_percent"], "category": result["category"]})
        return jsonify(ok=True, **result)

    @app.post("/api/risk")
    def api_risk():
        values = request.get_json(silent=True)
        if not isinstance(values, dict):
            values = request.form.to_dict()
        try:
            result = svc.risk.predict(values)
        except InputError as exc:
            return _error(str(exc), 400, "invalid_input")
        except ModelUnavailable as exc:
            return _error(str(exc), 503, "model_unavailable")
        except HTTPException:
            raise
        except Exception:
            app.logger.exception("Risk prediction failed")
            return _error("Unexpected error while estimating risk.", 500, "server_error")
        if "category" in result:
            headline = f"Predicted {result['target']}: {result['category']}"
            details = {"category": result["category"], "task": result["task"]}
        else:
            headline = f"Predicted {result['target']}: {result['score']}"
            details = {"score": result["score"], "task": result["task"]}
        log_history("risk", headline, details)
        return jsonify(ok=True, **result)

    @app.post("/api/history/clear")
    def api_history_clear():
        svc.db.clear()
        return jsonify(ok=True)

    # ---------------------------------------------------------------- errors
    @app.errorhandler(413)
    def too_large(_exc):
        return _error(f"The file is too large. The maximum size is {config.MAX_UPLOAD_MB} MB.",
                      413, "file_too_large")

    @app.errorhandler(404)
    def not_found(_exc):
        if request.path.startswith("/api/"):
            return _error("Not found.", 404, "not_found")
        return render_template("error.html", title="Page not found",
                               message="That page does not exist."), 404

    @app.errorhandler(405)
    def bad_method(_exc):
        return _error("Method not allowed.", 405, "method_not_allowed")

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"\n  {config.APP_NAME} is running at http://127.0.0.1:{port}\n  Press Ctrl+C to stop.\n")
    app.run(host="127.0.0.1", port=port, debug=False)
