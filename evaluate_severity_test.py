
import json
import csv
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image

from src import image_processing as ip


# ============================================================
# PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = Path(
    r"C:\Users\Arpit\OneDrive\Desktop\Plant_Disease_Project\Apple_Severity_Dataset\Restricted_Plant_Village_Dataset"
)

IMAGE_DIR = DATASET_DIR / "images" / "test"

MASK_DIR = DATASET_DIR / "masks" / "test"

MODEL_DIR = PROJECT_DIR / "models" / "severity_model"

MODEL_PATH = MODEL_DIR / "pixel_model.joblib"
META_PATH = MODEL_DIR / "severity_meta.json"

OUTPUT_DIR = PROJECT_DIR / "outputs"
CSV_PATH = OUTPUT_DIR / "severity_independent_test_results.csv"
SUMMARY_PATH = OUTPUT_DIR / "severity_independent_test_summary.json"

TOLERANCE = 5

# Test masks use different lesion colours:
# Black rot = Red
# Cedar rust = Blue
# Scab = Green

MASK_COLOURS = {
    "background": [
        [0, 0, 0]
    ],
    "leaf": [
        [255, 255, 255]
    ],
    "lesion": [
        [255, 0, 0],
        [0, 0, 255],
        [0, 255, 0]
    ]
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


# ============================================================
# MASK CONVERSION
# ============================================================

def mask_to_labels(mask_rgb):
    """
    Convert RGB annotation mask into:
    0 = background
    1 = leaf
    2 = lesion
    255 = unknown/unlabelled
    """

    labels = np.full(
        mask_rgb.shape[:2],
        255,
        dtype=np.uint8
    )

    for colour in MASK_COLOURS["background"]:
        colour = np.array(colour, dtype=np.int16)

        difference = np.abs(
            mask_rgb.astype(np.int16) - colour
        )

        matched = np.all(
            difference <= TOLERANCE,
            axis=2
        )

        labels[matched] = 0

    for colour in MASK_COLOURS["leaf"]:
        colour = np.array(colour, dtype=np.int16)

        difference = np.abs(
            mask_rgb.astype(np.int16) - colour
        )

        matched = np.all(
            difference <= TOLERANCE,
            axis=2
        )

        labels[matched] = 1

    for colour in MASK_COLOURS["lesion"]:
        colour = np.array(colour, dtype=np.int16)

        difference = np.abs(
            mask_rgb.astype(np.int16) - colour
        )

        matched = np.all(
            difference <= TOLERANCE,
            axis=2
        )

        labels[matched] = 2

    return labels


# ============================================================
# SEVERITY CALCULATION
# ============================================================

def severity_percentage(labels):
    """
    Severity = lesion pixels / (leaf pixels + lesion pixels) * 100
    """

    lesion_pixels = np.count_nonzero(labels == 2)
    leaf_pixels = np.count_nonzero(labels == 1)

    total_leaf_area = lesion_pixels + leaf_pixels

    if total_leaf_area == 0:
        return 0.0

    return (
        lesion_pixels / total_leaf_area
    ) * 100.0


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict_labels(rgb_image, classifier):
    """
    Use the same image-processing features and median smoothing
    as the trained severity model.
    """

    height, width = rgb_image.shape[:2]

    features = ip.pixel_features(rgb_image)

    predictions = classifier.predict(features)

    labels = predictions.astype(
        np.uint8
    ).reshape(height, width)

    labels = cv2.medianBlur(labels, 5)

    return labels


# ============================================================
# IMAGE AND MASK MATCHING
# ============================================================

def get_test_images():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Test image directory not found: {IMAGE_DIR}"
        )

    if not MASK_DIR.exists():
        raise FileNotFoundError(
            f"Test mask directory not found: {MASK_DIR}"
        )

    images = sorted(
        [
            path for path in IMAGE_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )

    return images


def find_matching_mask(image_path):
    """
    Match images and masks using their filename stem,
    regardless of file extension.
    """

    expected_stem = image_path.stem.lower()

    matches = [
        path for path in MASK_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and path.stem.lower() == expected_stem
    ]

    if len(matches) == 0:
        return None

    if len(matches) > 1:
        raise ValueError(
            f"Multiple masks found for {image_path.name}: {matches}"
        )

    return matches[0]


# ============================================================
# EVALUATION
# ============================================================

def evaluate():

    print("\nINDEPENDENT APPLE SEVERITY TEST EVALUATION")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not META_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {META_PATH}"
        )

    # Load existing model. No training is performed.
    classifier = joblib.load(MODEL_PATH)

    with open(META_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    max_side = metadata.get("max_side", 512)

    images = get_test_images()

    print(f"Found {len(images)} test images.")
    print("Evaluating without retraining the model...\n")

    if not images:
        raise RuntimeError("No test images found.")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    total_correct_pixels = 0
    total_valid_pixels = 0

    total_intersection = 0
    total_union = 0

    total_unknown_pixels = 0
    total_mask_pixels = 0

    for image_path in images:

        mask_path = find_matching_mask(image_path)

        if mask_path is None:
            print(
                f"SKIPPED: No matching mask for {image_path.name}"
            )
            continue

        # Load original test image
        pil_image = Image.open(image_path).convert("RGB")

        rgb = ip.limit_size(
            pil_image,
            max_side
        )

        # Load original test annotation mask
        mask_rgb = np.asarray(
            Image.open(mask_path).convert("RGB")
        )

        # Convert mask colours to class labels
        ground_truth = mask_to_labels(mask_rgb)

        # Resize mask labels to processed image dimensions
        height, width = rgb.shape[:2]

        if ground_truth.shape != (height, width):
            ground_truth = cv2.resize(
                ground_truth,
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

        # Generate model predictions
        predicted = predict_labels(
            rgb,
            classifier
        )

        # Ignore unknown mask pixels
        valid = ground_truth != 255

        valid_pixels = int(np.count_nonzero(valid))

        unknown_pixels = int(
            np.count_nonzero(~valid)
        )

        total_pixels = ground_truth.size

        total_unknown_pixels += unknown_pixels
        total_mask_pixels += total_pixels

        if valid_pixels == 0:
            print(
                f"SKIPPED: No labelled pixels in {image_path.name}"
            )
            continue

        # Actual severity from annotated test mask
        actual_severity = severity_percentage(
            ground_truth
        )

        # Predicted severity on the same labelled region
        predicted_valid = np.where(
            valid,
            predicted,
            255
        )

        predicted_severity = severity_percentage(
            predicted_valid
        )

        severity_mae = abs(
            actual_severity - predicted_severity
        )

        # Pixel accuracy on valid annotated pixels
        correct = (
            predicted[valid] == ground_truth[valid]
        )

        correct_pixels = int(
            np.count_nonzero(correct)
        )

        pixel_accuracy = (
            correct_pixels / valid_pixels
        )

        total_correct_pixels += correct_pixels
        total_valid_pixels += valid_pixels

        # Lesion intersection and union
        actual_lesion = (
            ground_truth == 2
        ) & valid

        predicted_lesion = (
            predicted == 2
        ) & valid

        intersection = int(
            np.count_nonzero(
                actual_lesion & predicted_lesion
            )
        )

        union = int(
            np.count_nonzero(
                actual_lesion | predicted_lesion
            )
        )

        total_intersection += intersection
        total_union += union

        lesion_iou = (
            intersection / union
            if union > 0
            else None
        )

        disease_name = image_path.stem.rsplit(
            "_", 1
        )[0]

        unknown_percent = (
            unknown_pixels / total_pixels
        ) * 100.0

        result = {
            "image": image_path.name,
            "disease": disease_name,
            "actual_severity_percent": round(
                actual_severity, 4
            ),
            "predicted_severity_percent": round(
                predicted_severity, 4
            ),
            "severity_mae_percentage_points": round(
                severity_mae, 4
            ),
            "pixel_accuracy": round(
                pixel_accuracy, 4
            ),
            "lesion_iou": (
                round(lesion_iou, 4)
                if lesion_iou is not None
                else ""
            ),
            "valid_pixels": valid_pixels,
            "unknown_mask_pixels": unknown_pixels,
            "unknown_mask_pixels_percent": round(
                unknown_percent, 4
            )
        }

        results.append(result)

        print(
            f"{image_path.name}: "
            f"Actual={actual_severity:.2f}% | "
            f"Predicted={predicted_severity:.2f}% | "
            f"MAE={severity_mae:.2f} pp | "
            f"Accuracy={pixel_accuracy:.4f}"
        )

    if not results:
        raise RuntimeError(
            "No images could be evaluated. Check image-mask matching."
        )

    # ========================================================
    # OVERALL METRICS
    # ========================================================

    overall_accuracy = (
        total_correct_pixels / total_valid_pixels
        if total_valid_pixels > 0
        else 0.0
    )

    overall_lesion_iou = (
        total_intersection / total_union
        if total_union > 0
        else None
    )

    severity_maes = [
        row["severity_mae_percentage_points"]
        for row in results
    ]

    overall_severity_mae = float(
        np.mean(severity_maes)
    )

    unknown_percent = (
        total_unknown_pixels / total_mask_pixels * 100.0
        if total_mask_pixels > 0
        else 0.0
    )

    # ========================================================
    # PER-DISEASE SUMMARY
    # ========================================================

    disease_summary = {}

    disease_names = sorted(
        set(row["disease"] for row in results)
    )

    for disease in disease_names:

        disease_rows = [
            row for row in results
            if row["disease"] == disease
        ]

        disease_summary[disease] = {
            "images_evaluated": len(disease_rows),
            "severity_mae_percentage_points": round(
                float(np.mean([
                    row["severity_mae_percentage_points"]
                    for row in disease_rows
                ])),
                4
            ),
            "mean_pixel_accuracy": round(
                float(np.mean([
                    row["pixel_accuracy"]
                    for row in disease_rows
                ])),
                4
            ),
            "images_with_annotated_lesions": sum(
                1 for row in disease_rows
                if row["actual_severity_percent"] > 0
            )
        }

    # ========================================================
    # SAVE DETAILED CSV
    # ========================================================

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = list(results[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # ========================================================
    # SAVE SUMMARY JSON
    # ========================================================

    summary = {
        "evaluation": "Independent original Apple test split",
        "images_evaluated": len(results),
        "severity_mae_percentage_points": round(
            overall_severity_mae, 4
        ),
        "pixel_accuracy": round(
            overall_accuracy, 4
        ),
        "lesion_iou": (
            round(overall_lesion_iou, 4)
            if overall_lesion_iou is not None
            else None
        ),
        "unlabelled_mask_pixels_percent": round(
            unknown_percent, 4
        ),
        "mask_tolerance": TOLERANCE,
        "lesion_annotation_colours": {
            "black_rot": "Red RGB (255, 0, 0)",
            "cedar_rust": "Blue RGB (0, 0, 255)",
            "scab": "Green RGB (0, 255, 0)"
        },
        "training_performed": False,
        "per_disease_results": disease_summary,
        "results_csv": str(CSV_PATH)
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ========================================================
    # PRINT FINAL RESULTS
    # ========================================================

    print("\n")
    print("=" * 65)
    print("CORRECTED INDEPENDENT TEST RESULTS")
    print("=" * 65)

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nSaved detailed results:")
    print(CSV_PATH)

    print("\nSaved summary:")
    print(SUMMARY_PATH)

    if unknown_percent > 5:
        print(
            "\nWARNING: More than 5% of mask pixels are unlabelled. "
            "Inspect annotation colours before interpreting metrics."
        )

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    evaluate()
