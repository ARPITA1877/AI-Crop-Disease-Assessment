"""SYNTHETIC data generators used ONLY by the automated tests.

The images and tables made here are artificial. They exist to prove that the training and
prediction code runs end to end. Any metrics obtained from them mean nothing about real crops.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BG, LEAF, LESION = (0, 0, 0), (0, 128, 0), (128, 0, 0)


def make_leaf_image(seed, lesion_fraction, size=160):
    """Return (rgb_image, rgb_mask). Grey background, green ellipse leaf, brown circular lesions."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (205, 205, 205), dtype=np.uint8)
    mask = np.zeros((size, size, 3), dtype=np.uint8)
    centre, axes = (size // 2, size // 2), (size // 2 - 12, size // 3)
    cv2.ellipse(img, centre, axes, 0, 0, 360, (45, 140, 50), -1)
    cv2.ellipse(mask, centre, axes, 0, 0, 360, LEAF, -1)
    leaf_area = np.pi * axes[0] * axes[1]
    target = lesion_fraction * leaf_area
    painted = 0.0
    while painted < target:
        r = int(rng.integers(5, 12))
        cx = int(rng.integers(centre[0] - axes[0] // 2, centre[0] + axes[0] // 2))
        cy = int(rng.integers(centre[1] - axes[1] // 2, centre[1] + axes[1] // 2))
        cv2.circle(img, (cx, cy), r, (115, 70, 30), -1)
        cv2.circle(mask, (cx, cy), r, LESION, -1)
        painted += np.pi * r * r * 0.6
    noise = rng.normal(0, 4, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, mask


def write_severity_dataset(root, n=16):
    root = Path(root)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img, mask = make_leaf_image(i, lesion_fraction=0.03 + 0.04 * (i % 8))
        cv2.imwrite(str(root / "images" / f"leaf_{i:02d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(root / "masks" / f"leaf_{i:02d}.png"), cv2.cvtColor(mask, cv2.COLOR_RGB2BGR))
    (root / "class_map.json").write_text(json.dumps(
        {"background": [list(BG)], "leaf": [list(LEAF)], "lesion": [list(LESION)]}), encoding="utf-8")
    return root


def write_risk_csv(path, n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "average_temperature": rng.uniform(15, 35, n),
        "relative_humidity": rng.uniform(30, 100, n),
        "leaf_wetness_hours": rng.uniform(0, 18, n),
        "rainfall_mm": rng.uniform(0, 40, n),
        "soil_moisture": rng.uniform(10, 60, n),
        "leaf_health_indicator": rng.uniform(0, 1, n),
        "crop": rng.choice(["Tomato", "Potato", "Apple"], n),
        "record_id": [f"rec_{i:05d}" for i in range(n)],
    })
    score = (df.relative_humidity / 100 + df.leaf_wetness_hours / 18 - df.leaf_health_indicator * 0.5
             + rng.normal(0, 0.15, n))
    df["risk_category"] = pd.cut(score, [-10, 0.6, 1.2, 10], labels=["Low", "Medium", "High"]).astype(str)
    df.to_csv(path, index=False)
    return path
