# Datasets

No datasets are bundled and nothing is downloaded automatically. Copy your own data as described below.

## 1. Disease classification images (PlantVillage / PlantDoc)

Any folder with **one sub-folder per class**:

```
C:\data\PlantVillage\
    Apple___Apple_scab\        img001.jpg ...
    Apple___healthy\           ...
    Tomato___Late_blight\      ...
```

Train with `python train_models.py disease --data C:\data\PlantVillage`. Keep large datasets outside this project folder.

## 2. Severity (images + masks, e.g. the apple dataset with CVAT masks)

Place files here:

```
dataset\severity\
    images\   apple_001.jpg, apple_002.jpg, ...
    masks\    apple_001.png, apple_002.png, ...       (same file name stem as the image)
    class_map.json
```

Export the CVAT annotations as **segmentation masks (PNG)**. The masks must separate three things: background, healthy leaf tissue and lesion. Find out which colours your masks use:

```
python train_models.py inspect-masks
```

then describe them in `class_map.json` (example - use your own colours):

```json
{
  "background": [[0, 0, 0]],
  "leaf":       [[0, 128, 0]],
  "lesion":     [[128, 0, 0]]
}
```

Then run `python train_models.py severity --note "apple leaves"`. At least 5 pairs are needed; 20% of the images are held out to measure error. With only 75 images, treat the resulting accuracy figures as rough.

If your masks mark only the lesions (and not the whole leaf), the leaf area is unknown and severity cannot be computed correctly - annotate the leaf as well, or tell me and the method can be adapted.

## 3. Risk (tabular)

A CSV such as `crop_disease_multimodal_20k_records.csv`.

```
python train_models.py inspect --csv path\to\file.csv
python train_models.py risk --csv path\to\file.csv --target <column_to_predict> --exclude <id_columns>
```

Numeric columns and text columns with fewer than 50 distinct values are used as features automatically. Text columns that look like IDs/filenames are skipped. Make sure no feature is derived from the target.

## sample_data/

`risk_template.csv` only shows the kind of columns that suit the risk module. It has no rows and cannot be used to train a model.
