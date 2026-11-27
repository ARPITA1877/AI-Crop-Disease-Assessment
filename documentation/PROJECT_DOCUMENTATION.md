# Project Documentation

**Title:** AI-Based Crop Disease Severity Assessment and Early Risk Prediction Using Plant Health and Environmental Factors
**Programme:** MCA (final year)

> Numbers about datasets and earlier experiments in this document are the ones recorded in the author's research notes. They were not recomputed by the software. Where a figure from this application would be needed (for example accuracy of a model trained through `train_models.py`), it must be taken from the output of that training run.

---

## 1. Abstract

Crop diseases cause yield and quality losses, and assessing them consistently in the field is difficult. This project builds a web-based decision-support application that treats three related but different problems separately: (A) **classifying** the disease visible in a leaf image, (B) **measuring** disease severity as the percentage of leaf area covered by lesions, and (C) **estimating risk** from plant-health and environmental variables. Disease classification uses MobileNetV2 transfer learning; severity uses a pixel-level Random Forest trained on annotated masks; risk uses a Random Forest trained on a tabular multimodal dataset. The application is written in Python with Flask and runs on a normal Windows laptop without a GPU. It reports only what trained models produce, shows held-out metrics recorded at training time, and states the limitations of each module. It does not claim presymptomatic detection.

## 2. Problem statement

Existing image-based tools usually output only a disease name. They do not say how much of the plant is affected, and they ignore environmental conditions that influence disease development. Lab-quality datasets also overstate how well models perform on field photographs. A practical system should (i) keep classification, severity measurement and risk estimation distinct, (ii) be honest about what has been validated, and (iii) be simple enough to run and demonstrate on ordinary hardware.

## 3. Objectives

1. Identify crop diseases from uploaded leaf images, for multiple crops.
2. Display crop, disease and prediction confidence.
3. Measure disease severity (lesion-area %) where annotated training data exists.
4. Estimate disease risk from plant-health and environmental factors with a trained model.
5. Provide general information and management/prevention guidance for detected diseases.
6. Present results in a responsive dashboard with stored history.
7. Keep the system lightweight, free of paid services, and runnable offline after installation.

## 4. Existing system

- Mobile/web apps that classify a leaf photo and return only a label.
- Models trained on controlled-background datasets (e.g. PlantVillage) that perform noticeably worse on field images (e.g. PlantDoc).
- Weather-based disease-forecast tools that are separate from image analysis.
- Manual visual scoring of severity, which is subjective and slow.

## 5. Proposed system

One application with three clearly separated modules and honest reporting:

| | Module A | Module B | Module C |
|---|---|---|---|
| Input | Leaf image | Leaf image | Numeric/categorical conditions |
| Output | Class label + confidence | Lesion area % + category + overlay | Predicted category or score + probabilities |
| Nature of output | Classification | Measurement | Statistical estimate |
| Model | MobileNetV2 | Random Forest (pixels) | Random Forest (table) |
| If model missing | "Not installed" message | "Not trained" message | "Not trained" message |

## 6. System architecture

```
 Browser (HTML / CSS / JavaScript)
        │  fetch() JSON / multipart
        ▼
 Flask app (app.py) ── routes, validation, error handlers
        │
        ├── src/image_processing.py  (validate upload, resize, colour features, overlay)
        ├── src/disease_detection.py ──► models/disease_model/   (Keras .keras + class_names.json)
        ├── src/severity_assessment.py ─► models/severity_model/ (pixel_model.joblib + meta)
        ├── src/risk_prediction.py ────► models/risk_model/      (risk_model.joblib + meta)
        ├── src/recommendations.py   (disease information, general advice)
        ├── src/database.py ─────────► outputs/history.db (SQLite, text only)
        └── src/charts.py ───────────► outputs/charts/*.png (Matplotlib)

 train_models.py  (offline)  data ──► trained model + metrics.json / *_meta.json
```

Models are loaded lazily and re-checked on each request while missing, so a model dropped into its folder is picked up without code changes. TensorFlow is imported only when a disease model file exists, so the rest of the application works without it.

## 7. Data flow diagram

**Level 0**

```
 User ──(leaf image / conditions)──► [ Crop Disease AI ] ──(label, severity %, risk, advice)──► User
                                          │      ▲
                                          ▼      │
                                   Trained models, SQLite history
```

**Level 1**

```
 (1) Upload image ─► [1.0 Validate image] ─invalid─► error message
                          │ valid
              ┌───────────┴────────────┐
              ▼                        ▼
   [2.0 Classify disease]     [3.0 Segment & measure severity]
   (MobileNetV2)              (pixel Random Forest)
              │                        │
              ▼                        ▼
   [4.0 Look up info]          lesion % + category + overlay
              └───────────┬────────────┘
                          ▼
 (2) Enter conditions ─► [5.0 Validate inputs] ─► [6.0 Risk model] ─► category/score + factors
                          ▼
                 [7.0 Save text result to SQLite] ─► [8.0 Dashboard & charts]
```

## 8. Module descriptions

**Module A - Disease detection.** The upload is validated (type, size, decodes as an image, minimum size), resized to the model's input size and passed to the Keras model. The top three classes with probabilities are returned. A low-confidence warning is shown below a display threshold of 60 % (a convention, not a validated cut-off). Class names such as `Tomato___Late_blight` are split into crop and disease; PlantDoc-style names are handled by a simpler rule.

**Module B - Severity assessment.** A Random Forest labels each pixel as background, healthy leaf or lesion using 12 colour features (RGB, HSV, Lab, blurred RGB). The label map is smoothed with a 5×5 median filter. Severity = lesion pixels ÷ (healthy leaf + lesion pixels) × 100. Categories (Negligible < 1 %, Low < 10 %, Moderate < 25 %, High < 50 %, Very high ≥ 50 %) are an illustrative display convention. If no leaf is found (< 2 % of the image) the application refuses to report a number.

**Module C - Environmental risk.** `train_models.py risk` trains a scikit-learn pipeline (median imputation for numeric columns, one-hot encoding for text columns, Random Forest). It records the target, features, training ranges, held-out metrics and feature importances. The Risk page builds its form from this record. Out-of-range inputs produce a warning. Importances shown are global model properties, not per-prediction explanations. There is no hand-written scoring formula.

**Results dashboard.** Stores text results only (no images) in SQLite and draws bar/line charts with Matplotlib.

## 9. Algorithms used

- **MobileNetV2 transfer learning:** depthwise-separable convolutions; ImageNet-pretrained base frozen, global-average-pooling + dropout (0.2) + softmax head trained first; optional fine-tuning of the last 30 layers at a low learning rate.
- **Random Forest:** an ensemble of decision trees trained on bootstrap samples with random feature subsets; predictions are the majority vote (classification) or mean (regression). Chosen because it handles mixed numeric/categorical data, needs little tuning, trains quickly on a CPU and gives feature importances.
- **Pixel classification for severity:** balanced sampling of pixels per class from training images, image-level train/test split so test pixels never come from training images.
- **Evaluation:** accuracy and macro-F1 (with a majority-class baseline) for classification; R² and MAE for regression; lesion IoU, pixel accuracy and mean absolute severity error (percentage points) for segmentation.

## 10. Datasets (from the research notes)

| Dataset | Description |
|---|---|
| PlantVillage | 162,916 images, 14 crops, 38 classes |
| PlantDoc (cleaned) | 2,549 images, 27 classes |
| crop_disease_multimodal_20k_records.csv | 20,050 records |
| Apple severity dataset | 75 apple images with CVAT masks |

None of these is bundled with the application. See `dataset/README.md` for the expected layout.

## 11. Experimental results reported in the research

| Experiment | Metric | Value |
|---|---|---|
| PlantDoc, MobileNetV2 | Accuracy | 51.44 % |
| Multimodal records, Random Forest classification | Accuracy | 82.37 % |

These come from earlier experiments and are **not** re-verified here. A model trained again with `train_models.py` may give different numbers, and those new numbers (printed at the end of training and saved in `metrics.json` / `*_meta.json`) are the ones to quote for that model. The gap between lab-style (PlantVillage) and field-style (PlantDoc) data is itself a finding: 51.44 % on PlantDoc shows that field images remain difficult.

## 12. Testing and verification

**Performed on the delivered code (Linux environment, Python 3.13, Flask 3.1, scikit-learn 1.9, pandas 3.0, OpenCV, Pillow, Matplotlib):**

- Syntax check of every Python file (`compileall`) and JavaScript (`node --check`).
- 27 automated tests (`python -m unittest discover -s tests`), all passing: all 8 pages and static files return HTTP 200; unknown routes return 404; missing file, text file renamed to .jpg, unsupported extension, tiny image and >8 MB upload are rejected with clear messages; each module returns "model unavailable" (HTTP 503) rather than a fabricated result when its model is missing; a corrupt/incomplete disease model is handled gracefully; risk and severity training, saving, loading and prediction run end to end; missing/invalid/out-of-range risk inputs are handled; regression and classification risk tasks both work; blank image gives "no leaf detected"; history and chart generation work.
- A real server start with `python app.py` and requests made with `curl`.

**Not verified (be ready to say so in the viva):**

- **TensorFlow code paths** (loading a real `.keras` model, `train_models.py disease`) were not executed because TensorFlow could not be installed in the build environment. The classifier's output handling was tested with a stand-in model object. Run the disease training once on your machine and check the Disease page.
- **`run_project.bat`** was not run on Windows (the build environment is Linux). It uses only standard commands, but run it once and report any message you see.
- The web pages were not viewed in a graphical browser here; layout and JavaScript behaviour were checked by code review and by testing the API they call.
- The models used in tests were trained on **synthetic** images/tables only to check the plumbing. No real-crop performance was measured by this software.

## 13. Limitations

- No trained models are bundled; each module is useful only after you create its model from your data.
- Random hold-out splits within one dataset can give optimistic estimates (e.g. near-duplicate images). Field performance is expected to be lower.
- The severity model is limited to the crop and lesion appearance in its (small) training set, and colour-based features can confuse lesions with similar-coloured background or shadows.
- The risk module learns associations in a table; it is not evidence of presymptomatic infection and has not been field-validated.
- Disease information is general guidance without pesticide names or doses.
- Single-image, single-leaf analysis only; no video, whole-field or drone imagery.

## 14. Future scope

- Collect field images and annotated masks for more crops, and train a deep segmentation network (e.g. U-Net) once enough annotations exist.
- Validate the risk model against real field weather logs with experiments designed to test early (presymptomatic) prediction.
- Evaluate with independent test sets and cross-dataset testing (train on PlantVillage, test on PlantDoc).
- Multi-language interface, mobile camera capture, offline TensorFlow Lite deployment.
- Integration with live weather and soil-sensor data.

## 15. Conclusion

The project demonstrates a clear separation between classifying a disease, measuring its severity and estimating environmental risk, in a lightweight application that refuses to fabricate results. Its value for the research lies in the transparent pipeline: training scripts that report honest held-out metrics, a user interface that shows those metrics and their limits, and documentation that distinguishes what was measured from what remains to be validated.

## 16. Installation guide

See `README.md` (Quick start, Command Prompt, VS Code, Troubleshooting).

## 17. User guide

1. **Home** - shows which modules currently have a model.
2. **Disease Detection** - click or drag a leaf photo (JPG/PNG/BMP/WEBP, ≤ 8 MB) → *Analyse image*. Read the crop/disease, confidence, other likely classes, then the information and management notes. Treat low-confidence results with caution.
3. **Severity** - upload a single leaf on a plain background → *Measure severity*. The overlay shows lesions in red.
4. **Risk** - fill in every field (training ranges are shown) → *Estimate risk*. Read the warnings and limitations.
5. **Dashboard** - history of analyses with charts. *Clear history* removes stored results.
6. **Research / Models / Developer** - project background, installed models with their recorded metrics, and developer details.
