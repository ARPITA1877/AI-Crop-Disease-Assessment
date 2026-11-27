# Crop Disease AI

**AI-Based Crop Disease Severity Assessment and Early Risk Prediction Using Plant Health and Environmental Factors**
MCA final-year project - Flask web application with three separate modules.

| Module | Question it answers | Technique | Needs |
|---|---|---|---|
| A. Disease detection | What does this leaf image look like? | MobileNetV2 (TensorFlow/Keras) classification | TensorFlow **and** a trained model you supply |
| B. Severity assessment | How much of the leaf is affected? | Pixel-level Random Forest segmentation → lesion-area % | A model trained from your annotated images |
| C. Environmental risk | How favourable are conditions for disease? | Random Forest on tabular data | A model trained from your CSV |

## What works out of the box - and what does not

This ZIP contains **no trained models and no datasets**. I did not train anything for you, and the application never invents results:

- The web app, all 8 pages, image validation, result history (SQLite) and dashboard charts work immediately.
- Each module shows a clear "model not installed / not trained" message until you create its model with `train_models.py` (steps below) or copy in a model you already trained.
- The figures from your research (PlantDoc MobileNetV2 51.44 %, multimodal Random Forest 82.37 %, etc.) are shown on the *About* and *Models* pages **labelled as "reported in the research, not recomputed"**.

## Quick start (Windows)

1. Install **Python 3.10 - 3.12** from python.org (tick *Add python.exe to PATH*). Python 3.13+ may not have a TensorFlow build yet - see Troubleshooting.
2. Right-click the ZIP → **Extract All…** (do not run it from inside the ZIP).
3. Open the extracted `Crop_Disease_AI_Project` folder and **double-click `run_project.bat`**.
   - First run: creates a `.venv`, installs dependencies (internet needed; TensorFlow is a few hundred MB, so it takes a while).
   - Later runs start in seconds.
4. Your browser opens at <http://127.0.0.1:5000>. Press **Ctrl+C** in the black window to stop.

### Command Prompt instead of double-click

```bat
cd C:\path\to\Crop_Disease_AI_Project
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-tensorflow.txt
python app.py
```

### VS Code

1. *File → Open Folder…* → choose `Crop_Disease_AI_Project`.
2. *Terminal → New Terminal*, then run the Command Prompt steps above (in PowerShell use `.venv\Scripts\Activate.ps1`; if scripts are blocked run `Set-ExecutionPolicy -Scope Process RemoteSigned` first).
3. *Ctrl+Shift+P → Python: Select Interpreter →* pick `.venv`.
4. Run `python app.py`, or press F5 on `app.py`.

## Creating the models

Run these inside the activated environment (`.venv\Scripts\activate`). Full details are in `dataset/README.md`.

### Module C - risk model (fastest to try)

```bat
python train_models.py inspect --csv C:\data\crop_disease_multimodal_20k_records.csv
python train_models.py risk --csv C:\data\crop_disease_multimodal_20k_records.csv --target <column> --exclude <id columns>
```

`inspect` lists the columns; choose the column to predict as `--target`. The script reports accuracy (or R²) on a held-out 20 % split, next to a majority-class baseline, and saves the feature list so the Risk page builds its form automatically. Make sure no feature is derived from the target.

### Module B - severity model (apple images + CVAT masks)

1. Put images in `dataset\severity\images\` and PNG masks in `dataset\severity\masks\` (same file-name stem).
2. `python train_models.py inspect-masks` shows the colours in your masks.
3. Create `dataset\severity\class_map.json` mapping those colours to `background`, `leaf`, `lesion`.
4. `python train_models.py severity --note "apple leaves"`

With 75 images the held-out set is only ~15 images - treat the printed error as a rough indication.

### Module A - disease model

```bat
python train_models.py disease --data C:\data\PlantVillage --epochs 5 --max-per-class 300
```

`--data` is a folder with one sub-folder per class. `--max-per-class` keeps training feasible on a laptop CPU. Without it, 160k+ images on CPU will take many hours. The script downloads MobileNetV2's small ImageNet starting weights once (use `--no-pretrained` to avoid that). Already have a trained model? Put `model.keras` and `class_names.json` in `models\disease_model\` (format in that folder's README).

After training, **restart is not required** for a model that was missing at startup - the app checks again on the next request - but restarting is the safest way to be sure.

## Folder map

```
app.py                  Flask application (routes + JSON API)
train_models.py         Train/evaluate the three models from your data
run_project.bat         One-click setup and start (Windows)
requirements.txt        Core dependencies
requirements-tensorflow.txt   Optional, for Module A
src/                    disease_detection, severity_assessment, risk_prediction,
                        image_processing, recommendations, charts, database, config
templates/  static/     Web pages, CSS, JavaScript
models/                 Put/created models go here (one folder per module)
dataset/                Dataset instructions; sample_data/ has a header-only CSV template
outputs/                history.db and chart images (created at run time)
tests/                  27 automated tests (python -m unittest discover -s tests -v)
documentation/          Project report, user guide, viva questions & answers
```

## Customising

- Developer name, institute, guide, e-mail: `src/config.py` (`DEVELOPER`).
- Severity category bands and the low-confidence threshold: `src/config.py`. They are display conventions, not validated standards.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Python was not found" | Reinstall Python with *Add to PATH* ticked, or install the *py launcher*. |
| TensorFlow install fails | Check your Python version supports it (https://www.tensorflow.org/install/pip); 3.10-3.12 is the safest. The rest of the app still works. To retry later: delete `.venv\.tf_checked` and run `run_project.bat` again. |
| Disease page says model not installed | Expected until you train/copy a model - see "Creating the models". |
| Port 5000 in use | `set PORT=5050` then `python app.py`. |
| Risk model error after upgrading packages | `.joblib` files are tied to the scikit-learn version; re-run the training command. |
| Reset history | Delete the `outputs` folder contents, or use *Clear history* on the Dashboard. |

## Testing

```bat
python -m unittest discover -s tests -v
```

The tests build small models from **synthetic** data purely to check that the code runs end to end; their metrics say nothing about real crops. See `documentation/PROJECT_DOCUMENTATION.md` §12 for what was and was not verified.
