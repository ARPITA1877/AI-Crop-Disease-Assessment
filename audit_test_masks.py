
import json
from pathlib import Path
import numpy as np
from PIL import Image

base = Path(
    r"C:\Users\Arpit\OneDrive\Desktop\Plant_Disease_Project"
    r"\Apple_Severity_Dataset\Restricted_Plant_Village_Dataset"
)

mask_dir = base / "masks" / "test"
class_map = Path("dataset/severity/class_map.json")

roles = json.loads(class_map.read_text(encoding="utf-8"))
tolerance = 5

for role in ("background", "leaf", "lesion"):
    colors = roles[role]
    if colors and isinstance(colors[0], int):
        colors = [colors]
    roles[role] = [tuple(c) for c in colors]

print("\nTEST MASK COLOUR AUDIT")
print("=" * 75)

for path in sorted(mask_dir.iterdir()):
    if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        continue

    arr = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)

    counts = {}
    recognised = np.zeros(arr.shape[:2], dtype=bool)

    for role in ("background", "leaf", "lesion"):
        hit_total = np.zeros(arr.shape[:2], dtype=bool)

        for color in roles[role]:
            hit = np.all(
                np.abs(arr - np.array(color, dtype=np.int16)) <= tolerance,
                axis=2
            )
            hit_total |= hit

        counts[role] = int(hit_total.sum())
        recognised |= hit_total

    total = arr.shape[0] * arr.shape[1]
    unknown = 100 * (total - recognised.sum()) / total

    print(
        f"{path.name:22} "
        f"Background={counts['background']:7} "
        f"Leaf={counts['leaf']:7} "
        f"Lesion={counts['lesion']:7} "
        f"Unknown={unknown:6.2f}%"
    )

print("\nAudit complete.")
