#!/usr/bin/env python
"""Train the three models used by the web application, from YOUR data.

Nothing is downloaded automatically (except the small ImageNet starting weights for
MobileNetV2 when training the disease model - use --no-pretrained to avoid even that).

Commands
--------
  python train_models.py inspect --csv dataset/crop_disease_multimodal_20k_records.csv
  python train_models.py risk --csv <file.csv> --target <column>

  python train_models.py inspect-masks                       # list mask colours
  python train_models.py severity                            # uses dataset/severity/

  python train_models.py disease --data <folder with one sub-folder per class>

Every command prints the real metrics it measured on held-out data and saves them next
to the model, so the web application can show them. See README.md for details.
"""
import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


# =============================================================================
# Risk model (tabular Random Forest)
# =============================================================================
def inspect_csv(csv_path):
    import pandas as pd

    df = pd.read_csv(csv_path)
    print(f"\n{csv_path}: {len(df)} rows, {df.shape[1]} columns\n")
    print(f"{'column':35} {'dtype':10} {'unique':>7} {'missing':>8}  examples")
    for col in df.columns:
        examples = ", ".join(map(str, df[col].dropna().unique()[:4]))
        print(f"{col[:35]:35} {str(df[col].dtype):10} {df[col].nunique():>7} {int(df[col].isna().sum()):>8}  {examples[:60]}")
    print("\nPick the column you want to predict and run:\n"
          f"  python train_models.py risk --csv {csv_path} --target <column>\n")


def train_risk(csv_path, target, out_dir, exclude=(), features=None, task=None,
               test_size=0.2, n_estimators=200, seed=42):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    csv_path, out_dir = Path(csv_path), Path(out_dir)
    df = pd.read_csv(csv_path)
    if target not in df.columns:
        raise SystemExit(f"Target column '{target}' not found. Columns are:\n  " + "\n  ".join(df.columns))
    df = df.dropna(subset=[target]).reset_index(drop=True)
    if len(df) < 50:
        raise SystemExit(f"Only {len(df)} usable rows - too few to train and test a model.")

    candidates = list(features) if features else [c for c in df.columns if c != target and c not in set(exclude)]
    missing_cols = [c for c in candidates if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Unknown feature columns: {missing_cols}")

    numeric_cols, cat_cols, dropped = [], [], []
    for col in candidates:
        series = df[col]
        if series.isna().mean() > 0.4:
            dropped.append((col, "more than 40% missing"))
        elif series.nunique(dropna=True) <= 1:
            dropped.append((col, "constant"))
        elif pd.api.types.is_bool_dtype(series):
            cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        elif series.nunique() > 50:
            dropped.append((col, f"{series.nunique()} distinct text values (looks like an ID/filename)"))
        else:
            cat_cols.append(col)
    if not numeric_cols and not cat_cols:
        raise SystemExit("No usable feature columns remain.")
    for col, why in dropped:
        print(f"  skipped feature '{col}': {why}")

    X = df[numeric_cols + cat_cols].copy()
    for col in cat_cols:
        X[col] = X[col].fillna("Unknown").astype(str)
    y = df[target]

    if task is None:
        task = "regression" if (pd.api.types.is_numeric_dtype(y) and y.nunique() > 10) else "classification"
    if task == "classification":
        y = y.astype(str)
    print(f"\nTask: {task} | target: {target} | features: {len(numeric_cols)} numeric + {len(cat_cols)} categorical")
    print("Reminder: make sure no feature is derived from the target (that would inflate accuracy).")

    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ], remainder="drop")
    if task == "classification":
        est = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=seed)
    else:
        est = RandomForestRegressor(n_estimators=n_estimators, n_jobs=-1, random_state=seed)
    pipe = Pipeline([("pre", pre), ("model", est)])

    stratify = None
    if task == "classification" and y.value_counts().min() >= 2:
        stratify = y
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)

    if task == "classification":
        baseline = float(y_te.value_counts(normalize=True).max())
        metrics = {
            "accuracy": round(float(accuracy_score(y_te, pred)), 4),
            "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
            "majority_class_baseline_accuracy": round(baseline, 4),
        }
    else:
        metrics = {
            "r2": round(float(r2_score(y_te, pred)), 4),
            "mean_absolute_error": round(float(mean_absolute_error(y_te, pred)), 4),
        }

    # Group one-hot columns back to the original feature names.
    names = list(pipe.named_steps["pre"].get_feature_names_out())
    importances = pipe.named_steps["model"].feature_importances_
    grouped = Counter()
    for name, imp in zip(names, importances):
        if name.startswith("num__"):
            grouped[name[5:]] += float(imp)
        else:
            body = name[5:]
            owner = next((c for c in sorted(cat_cols, key=len, reverse=True) if body.startswith(c + "_")), body)
            grouped[owner] += float(imp)
    ranked = [{"feature": k, "importance": round(v, 4)} for k, v in grouped.most_common()]

    def _num_meta(col):
        s = X_tr[col].dropna()
        return {"name": col, "min": float(s.min()) if len(s) else None,
                "max": float(s.max()) if len(s) else None,
                "median": float(s.median()) if len(s) else None}

    meta = {
        "task": task,
        "target": target,
        "algorithm": "Random Forest",
        "n_estimators": n_estimators,
        "trained_on": csv_path.name,
        "trained_at": _now(),
        "n_rows": int(len(df)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "numeric_features": [_num_meta(c) for c in numeric_cols],
        "categorical_features": [{"name": c, "categories": sorted(X_tr[c].unique().tolist())} for c in cat_cols],
        "metrics": metrics,
        "feature_importances": ranked,
        "evaluation_note": "Metrics come from a random hold-out split of the same dataset.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_dir / "risk_model.joblib")
    _write_json(out_dir / "risk_meta.json", meta)

    print(f"\nHeld-out results ({len(X_te)} rows): {metrics}")
    print("Top features:", ", ".join(f"{r['feature']} ({r['importance']:.2f})" for r in ranked[:6]))
    print(f"Saved model to {out_dir}\n")
    return meta


# =============================================================================
# Severity model (pixel classifier trained from image + mask pairs)
# =============================================================================
def _pair_images_and_masks(images_dir, masks_dir):
    images = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    masks = {}
    for p in Path(masks_dir).iterdir():
        if p.suffix.lower() in IMAGE_EXTS:
            masks[p.stem.lower()] = p
    pairs = []
    for img in images:
        stem = img.stem.lower()
        for key in (stem, stem + "_mask", stem + "-mask", "mask_" + stem, stem + "_segmentation"):
            if key in masks:
                pairs.append((img, masks[key]))
                break
    return pairs, len(images)


def _load_class_map(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    roles = {}
    for role in ("background", "leaf", "lesion"):
        if role not in raw:
            raise SystemExit(f"class_map.json must contain the key '{role}'.")
        colors = raw[role]
        if colors and isinstance(colors[0], int):
            colors = [colors]
        roles[role] = [tuple(int(v) for v in c) for c in colors]
    return roles


def _mask_to_labels(mask_rgb, roles, tol):
    import numpy as np

    labels = np.full(mask_rgb.shape[:2], 255, dtype=np.uint8)  # 255 = unlabelled (ignored)
    m = mask_rgb.astype(np.int16)
    for value, role in ((0, "background"), (1, "leaf"), (2, "lesion")):
        for color in roles[role]:
            hit = np.all(np.abs(m - np.array(color, dtype=np.int16)) <= tol, axis=2)
            labels[hit] = value
    return labels


def inspect_masks(masks_dir, limit=10):
    import numpy as np
    from PIL import Image

    files = sorted(p for p in Path(masks_dir).iterdir() if p.suffix.lower() in IMAGE_EXTS)[:limit]
    if not files:
        raise SystemExit(f"No mask images found in {masks_dir}")
    totals = Counter()
    for f in files:
        arr = np.asarray(Image.open(f).convert("RGB")).reshape(-1, 3)
        colors, counts = np.unique(arr, axis=0, return_counts=True)
        for c, n in zip(colors, counts):
            totals[tuple(int(v) for v in c)] += int(n)
    print(f"\nColours found in the first {len(files)} masks of {masks_dir}:")
    for color, n in totals.most_common(12):
        print(f"  RGB {list(color)}  ->  {n} pixels")
    print("\nCreate dataset/severity/class_map.json assigning these colours to roles, e.g.\n"
          '  {"background": [[0,0,0]], "leaf": [[0,128,0]], "lesion": [[128,0,0]]}\n')


def train_severity(dataset_dir, out_dir, max_side=512, pixels_per_image=4000, test_fraction=0.2,
                   seed=42, n_estimators=60, tolerance=5, note=None):
    import cv2
    import joblib
    import numpy as np
    from PIL import Image
    from sklearn.ensemble import RandomForestClassifier

    from src import image_processing as ip
    from src.severity_assessment import segment, severity_from_labels

    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    images_dir, masks_dir = dataset_dir / "images", dataset_dir / "masks"
    class_map = dataset_dir / "class_map.json"
    for p in (images_dir, masks_dir, class_map):
        if not p.exists():
            raise SystemExit(f"Missing {p}. See dataset/README.md for the expected layout.")
    roles = _load_class_map(class_map)
    pairs, n_images = _pair_images_and_masks(images_dir, masks_dir)
    print(f"Found {n_images} images, {len(pairs)} with a matching mask.")
    if len(pairs) < 5:
        raise SystemExit("At least 5 image/mask pairs are needed (so some can be held out for testing).")

    rng = random.Random(seed)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    n_test = max(1, int(round(len(pairs) * test_fraction)))
    test_idx, train_idx = set(order[:n_test]), order[n_test:]

    def load_pair(img_path, mask_path):
        rgb = ip.limit_size(Image.open(img_path).convert("RGB"), max_side)
        mask = np.asarray(Image.open(mask_path).convert("RGB"))
        labels = _mask_to_labels(mask, roles, tolerance)
        labels = cv2.resize(labels, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        return rgb, labels

    np_rng = np.random.default_rng(seed)
    feats, targets = [], []
    unlabeled = 0
    total_px = 0
    for i in train_idx:
        rgb, labels = load_pair(*pairs[i])
        unlabeled += int(np.count_nonzero(labels == 255))
        total_px += labels.size
        flat = labels.ravel()
        full = ip.pixel_features(rgb)
        for cls in (0, 1, 2):
            idx = np.flatnonzero(flat == cls)
            if len(idx) > pixels_per_image:
                idx = np_rng.choice(idx, pixels_per_image, replace=False)
            if len(idx):
                feats.append(full[idx])
                targets.append(np.full(len(idx), cls, dtype=np.uint8))
    if unlabeled / max(total_px, 1) > 0.2:
        print(f"  WARNING: {100 * unlabeled / total_px:.0f}% of mask pixels match no colour in class_map.json "
              "- check the colours with 'python train_models.py inspect-masks'.")
    X, y = np.concatenate(feats), np.concatenate(targets)
    present = set(np.unique(y).tolist())
    if present != {0, 1, 2}:
        names = {0: "background", 1: "leaf", 2: "lesion"}
        raise SystemExit("Training pixels for these roles were not found: "
                         + ", ".join(names[c] for c in (0, 1, 2) if c not in present)
                         + ". Check class_map.json against your masks.")
    print(f"Training on {len(train_idx)} images ({len(y)} sampled pixels)...")
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=18, min_samples_leaf=5,
                                 n_jobs=-1, random_state=seed)
    clf.fit(X, y)

    inter = union = correct = valid = 0
    gt_sev, pr_sev = [], []
    for i in sorted(test_idx):
        rgb, gt = load_pair(*pairs[i])
        pred = segment(rgb, clf)
        mask_valid = gt != 255
        correct += int(np.count_nonzero((pred == gt) & mask_valid))
        valid += int(np.count_nonzero(mask_valid))
        pl, gl = (pred == 2) & mask_valid, (gt == 2)
        inter += int(np.count_nonzero(pl & gl))
        union += int(np.count_nonzero(pl | gl))
        g_pct, _, _ = severity_from_labels(np.where(gt == 255, 0, gt))
        p_pct, _, _ = severity_from_labels(pred)
        gt_sev.append(g_pct)
        pr_sev.append(p_pct)
    mae = float(np.mean(np.abs(np.array(gt_sev) - np.array(pr_sev))))
    corr = float(np.corrcoef(gt_sev, pr_sev)[0, 1]) if len(gt_sev) >= 3 and np.std(gt_sev) > 0 and np.std(pr_sev) > 0 else None
    metrics = {
        "lesion_iou": round(inter / union, 4) if union else None,
        "pixel_accuracy": round(correct / valid, 4) if valid else None,
        "severity_mae_percentage_points": round(mae, 3),
        "severity_correlation": round(corr, 3) if corr is not None else None,
    }
    meta = {
        "classes": {"0": "background", "1": "leaf", "2": "lesion"},
        "max_side": max_side,
        "n_images": len(pairs),
        "n_train_images": len(train_idx),
        "n_test_images": len(test_idx),
        "metrics": metrics,
        "trained_at": _now(),
        "note": note or "trained on the images in dataset/severity/",
        "evaluation_note": "Metrics are measured on images held out from training (image-level split).",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_dir / "pixel_model.joblib")
    _write_json(out_dir / "severity_meta.json", meta)
    print(f"Held-out results on {len(test_idx)} images: {metrics}")
    print(f"Saved model to {out_dir}\n")
    return meta


# =============================================================================
# Disease classification model (MobileNetV2 transfer learning) - needs TensorFlow
# =============================================================================
def train_disease(data_dir, out_dir, img_size=224, batch_size=32, epochs=5, fine_tune_epochs=0,
                  val_split=0.2, max_per_class=None, seed=42, pretrained=True):
    try:
        import tensorflow as tf
    except ImportError:
        raise SystemExit("TensorFlow is not installed. Run: pip install -r requirements-tensorflow.txt")

    data_dir, out_dir = Path(data_dir), Path(out_dir)
    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir()) if data_dir.is_dir() else []
    if len(class_dirs) < 2:
        raise SystemExit(f"{data_dir} must contain one sub-folder per class (at least 2).")
    class_names = [p.name for p in class_dirs]
    n_classes = len(class_names)

    rng = random.Random(seed)
    train_items, val_items = [], []
    for idx, cdir in enumerate(class_dirs):
        files = sorted(f for f in cdir.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
        rng.shuffle(files)
        if max_per_class:
            files = files[:max_per_class]
        n_val = max(1, int(round(len(files) * val_split))) if len(files) >= 2 else 0
        val_items += [(str(f), idx) for f in files[:n_val]]
        train_items += [(str(f), idx) for f in files[n_val:]]
    print(f"{n_classes} classes | {len(train_items)} training images | {len(val_items)} validation images")
    if not train_items or not val_items:
        raise SystemExit("Not enough images found.")

    def make_ds(items, training):
        paths = tf.constant([p for p, _ in items])
        labels = tf.constant([l for _, l in items], dtype=tf.int32)
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            ds = ds.shuffle(min(len(items), 5000), seed=seed)

        def load(path, label):
            img = tf.image.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            img = tf.image.resize(img, (img_size, img_size))
            if training:
                img = tf.image.random_flip_left_right(img)
            return tf.cast(img, tf.float32), tf.one_hot(label, n_classes)

        return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds, val_ds = make_ds(train_items, True), make_ds(val_items, False)

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # raw 0-255 in, MobileNetV2 range inside
    base = tf.keras.applications.MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False,
                                             weights="imagenet" if pretrained else None)
    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=epochs)

    if fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs)

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    _write_json(out_dir / "class_names.json", class_names)
    metrics = {
        "validation_accuracy": round(float(val_acc), 4),
        "validation_loss": round(float(val_loss), 4),
        "epochs": epochs,
        "fine_tune_epochs": fine_tune_epochs,
        "n_classes": n_classes,
        "n_train_images": len(train_items),
        "n_validation_images": len(val_items),
        "image_size": img_size,
        "dataset_folder": data_dir.name,
        "trained_at": _now(),
        "evaluation_note": "Random validation split of the same dataset - not an independent test set. "
                           "Near-duplicate images can make such splits optimistic.",
    }
    _write_json(out_dir / "metrics.json", metrics)
    print(f"Validation accuracy: {val_acc:.4f}\nSaved model to {out_dir}\n")
    return metrics


# =============================================================================
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="show the columns of a CSV file")
    p.add_argument("--csv", required=True)

    p = sub.add_parser("risk", help="train the environmental risk model")
    p.add_argument("--csv", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--exclude", nargs="*", default=[], help="columns to leave out (IDs, leaky columns)")
    p.add_argument("--features", nargs="*", default=None, help="use only these columns")
    p.add_argument("--task", choices=["classification", "regression"], default=None)
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--out", default=str(BASE_DIR / "models" / "risk_model"))

    p = sub.add_parser("inspect-masks", help="list the colours used in the mask images")
    p.add_argument("--dataset", default=str(BASE_DIR / "dataset" / "severity"))

    p = sub.add_parser("severity", help="train the severity segmentation model")
    p.add_argument("--dataset", default=str(BASE_DIR / "dataset" / "severity"))
    p.add_argument("--note", default=None, help="short description shown in the app, e.g. 'apple leaves'")
    p.add_argument("--out", default=str(BASE_DIR / "models" / "severity_model"))

    p = sub.add_parser("disease", help="train the MobileNetV2 disease classifier (needs TensorFlow)")
    p.add_argument("--data", required=True, help="folder containing one sub-folder per class")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--fine-tune-epochs", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--max-per-class", type=int, default=None, help="cap images per class (faster on a laptop)")
    p.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet starting weights")
    p.add_argument("--out", default=str(BASE_DIR / "models" / "disease_model"))

    args = parser.parse_args(argv)
    if args.command == "inspect":
        inspect_csv(args.csv)
    elif args.command == "risk":
        train_risk(args.csv, args.target, args.out, exclude=args.exclude, features=args.features,
                   task=args.task, n_estimators=args.n_estimators)
    elif args.command == "inspect-masks":
        inspect_masks(Path(args.dataset) / "masks")
    elif args.command == "severity":
        train_severity(args.dataset, args.out, note=args.note)
    elif args.command == "disease":
        train_disease(args.data, args.out, img_size=args.img_size, batch_size=args.batch_size,
                      epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs,
                      max_per_class=args.max_per_class, pretrained=not args.no_pretrained)


if __name__ == "__main__":
    main()
