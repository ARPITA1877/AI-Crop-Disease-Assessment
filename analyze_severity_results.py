
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "outputs" / "severity_independent_test_results.csv"

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Results file not found: {CSV_FILE}")

groups = defaultdict(list)

with open(CSV_FILE, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        groups[row["disease"]].append(row)

summary = {}

print("\nDISEASE-WISE SEVERITY MODEL ANALYSIS")
print("=" * 65)

for disease, rows in sorted(groups.items()):
    mae = [
        float(row["severity_mae_percentage_points"])
        for row in rows
    ]

    accuracy = [
        float(row["pixel_accuracy"])
        for row in rows
    ]

    iou_values = [
        float(row["lesion_iou"])
        for row in rows
        if row["lesion_iou"].strip() != ""
    ]

    result = {
        "images": len(rows),
        "mean_severity_mae_percentage_points": round(
            float(np.mean(mae)), 4
        ),
        "mean_pixel_accuracy": round(
            float(np.mean(accuracy)), 4
        ),
        "mean_lesion_iou": (
            round(float(np.mean(iou_values)), 4)
            if iou_values else None
        )
    }

    summary[disease] = result

    print(f"\nDisease: {disease}")
    print(f"Images: {result['images']}")
    print(f"Mean Severity MAE: {result['mean_severity_mae_percentage_points']} pp")
    print(f"Mean Pixel Accuracy: {result['mean_pixel_accuracy']}")
    print(f"Mean Lesion IoU: {result['mean_lesion_iou']}")

output_file = BASE_DIR / "outputs" / "severity_disease_wise_analysis.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)

print("\nAnalysis saved successfully:")
print(output_file)
