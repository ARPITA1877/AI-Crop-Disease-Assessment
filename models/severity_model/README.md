# Severity model folder

`python train_models.py severity` creates two files here:

- `pixel_model.joblib` - the trained pixel classifier
- `severity_meta.json` - training details and held-out metrics

They are produced from your annotated images (see `dataset/README.md`). No trained model is bundled with this project, and no severity value is ever shown without one.
