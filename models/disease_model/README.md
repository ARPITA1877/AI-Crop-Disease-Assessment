# Disease model folder

Put these files here to enable **Module A (Disease Detection)**:

| File | What it is |
|---|---|
| `model.keras` (or `model.h5`) | Trained Keras classifier. Input: 224×224 RGB image with raw 0–255 pixel values (the rescaling to MobileNetV2's range must be inside the model). Output: softmax over classes. |
| `class_names.json` | JSON list of class names, in the same order as the model's outputs. e.g. `["Apple___Apple_scab", "Apple___healthy", ...]` |
| `metrics.json` *(optional)* | Measured metrics shown on the Models page. |

The easiest way to create all three is:

```
python train_models.py disease --data path\to\PlantVillage --epochs 5 --max-per-class 300
```

where the data folder has one sub-folder per class. A model trained elsewhere also works as long as it follows the table above.

No trained model is bundled with this project.
