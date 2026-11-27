
"""Central configuration."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

APP_NAME = "Crop Disease AI"
PROJECT_TITLE = (
    "AI-Based Crop Disease Severity Assessment and Early Risk Prediction "
    "Using Plant Health and Environmental Factors"
)

# Upload rules
MAX_UPLOAD_MB = 8
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
MIN_IMAGE_SIDE = 32
MAX_IMAGE_PIXELS = 40_000_000

# Disease classification
LOW_CONFIDENCE_THRESHOLD = 0.60

# Severity
SEVERITY_MAX_SIDE = 512
SEVERITY_BANDS = [
    (1.0, "Negligible"),
    (10.0, "Low"),
    (25.0, "Moderate"),
    (50.0, "High"),
    (float("inf"), "Very high"),
]

# Developer page
DEVELOPER = {
    "developers": [
        {
            "name": "Arpita Jogdand",
            "email": "arpitajogdand77@gmail.com",
            "linkedin": "https://www.linkedin.com/in/arpita-jogdand",
            "github": "https://github.com/ARPITA1877",
        },
        {
            "name": "Yogita Patil",
            "email": "yogita80patil84@gmail.com",
            "linkedin": "",
                    },
    ],
    "programme": "MCA (Final Year)",
    "institute": "International Institute of Management Science, Chinchwad, Pune",
    "guides": [
        "Dr. Ashwini Brahme",
        "Prof. Yugandhara Patil",
    ],
}

# Research dataset information
RESEARCH_DATASETS = [
    {"name": "PlantVillage", "detail": "162,916 images, 14 crops, 38 classes"},
    {"name": "PlantDoc (cleaned)", "detail": "2,549 images, 27 classes"},
    {"name": "crop_disease_multimodal_20k_records.csv", "detail": "20,050 records"},
    {"name": "Apple severity dataset", "detail": "75 apple images with CVAT masks"},
]

RESEARCH_RESULTS = [
    {
        "experiment": "PlantDoc, MobileNetV2 classification",
        "metric": "Accuracy",
        "value": "51.44%",
    },
    {
        "experiment": "Multimodal records, Random Forest classification",
        "metric": "Accuracy",
        "value": "82.37%",
    },
]
