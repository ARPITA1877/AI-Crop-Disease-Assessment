# Risk model folder

`python train_models.py risk --csv <file> --target <column>` creates two files here:

- `risk_model.joblib` - the trained scikit-learn pipeline (Random Forest)
- `risk_meta.json` - the feature list, target, held-out metrics and feature importances

The Risk page builds its input form from `risk_meta.json`. No trained model is bundled with this project.

Note: `.joblib` files are tied to the scikit-learn version that created them. Train and run on the same computer / environment.
