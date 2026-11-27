# Viva Questions and Answers

Short, plain answers you can expand on. Where an answer involves a number from your own experiments, quote the number from your own results.

## A. Project basics

**1. What is your project about?**
A web application that, for a crop leaf, (a) names the likely disease from an image, (b) measures how much of the leaf is affected, and (c) estimates disease risk from plant-health and environmental data. These are three separate modules.

**2. Why are classification, severity and risk kept separate?**
They answer different questions and are different kinds of results: classification is a label, severity is a measurement, risk is a statistical estimate. Mixing them would make results sound more certain than they are.

**3. What is the problem with existing systems?**
Most only give a disease name, ignore severity and weather, and are trained on clean lab images that perform worse on field photos.

**4. What is the novelty or contribution?**
Combining classification, severity measurement and environmental risk in one lightweight, transparent system, and reporting honest held-out metrics and limitations instead of overstated claims.

**5. Does your system detect disease before symptoms appear?**
No. The risk module only estimates how closely the entered conditions resemble past records. Detecting presymptomatic infection would need dedicated experiments, which have not been done.

## B. Technology choices

**6. Why Flask?**
It is a small, easy-to-learn Python web framework that runs on a normal laptop and fits a single-user demonstration.

**7. Why MobileNetV2?**
It is a light CNN designed for devices with limited computing power, works on CPU, and transfers well from ImageNet to leaf images.

**8. What is transfer learning?**
Starting from a network already trained on a large dataset (ImageNet) and training only a new final layer (and optionally a few top layers) on our data. It needs less data and time.

**9. Why Random Forest for the risk model?**
It handles numeric and categorical columns, needs little tuning, trains fast on a CPU, resists overfitting better than a single tree, and gives feature importances.

**10. Why Random Forest on pixels for severity instead of a deep network?**
Only a small annotated dataset exists (75 apple images). A deep segmentation network needs many more masks. A pixel classifier trained on sampled pixels works with limited annotations and runs without a GPU. A U-Net is listed as future work.

**11. Why SQLite?**
It needs no server, is part of Python, and is enough for optional local history of text results.

**12. Why Matplotlib/Pandas/NumPy?**
Pandas and NumPy handle tables and arrays; Matplotlib draws the dashboard charts to image files.

## C. Machine learning concepts

**13. What is a CNN?**
A neural network that uses convolution filters to detect local patterns (edges, textures) in images, building up to complex features.

**14. What does the softmax layer do?**
It converts the final scores into probabilities that sum to 1 across the classes. The largest is shown as "confidence".

**15. Is "confidence" the same as accuracy?**
No. Confidence is the model's probability for one prediction; accuracy is how often the model is right on a test set. A model can be confidently wrong.

**16. What is overfitting and how do you check for it?**
When a model memorises training data and does poorly on new data. We measure on held-out data that the model never trained on and compare it with training performance.

**17. Why hold out data (train/test split)?**
To estimate performance on unseen data. For severity we split by image so no test pixel comes from a training image.

**18. What is a majority-class baseline and why do you report it?**
Always predicting the most common class. If a model barely beats it, the accuracy is not impressive. The risk training script prints it next to accuracy.

**19. What is data leakage?**
When a feature contains information derived from the target or from test data, inflating results. For the risk model we must not use any column derived from the target.

**20. What are accuracy, macro-F1, R², MAE, IoU?**
Accuracy: fraction correct. Macro-F1: average F1 across classes, so small classes count equally. R²: share of variance explained (regression). MAE: average absolute error. IoU: overlap of predicted and true lesion area ÷ their union.

**21. How is severity calculated?**
Lesion pixels ÷ (healthy leaf pixels + lesion pixels) × 100, from the segmentation of the image.

**22. Are your severity categories a scientific scale?**
No. They are an illustrative convention for display (Negligible, Low, Moderate, High, Very high). Standard disease-rating scales differ by crop and disease.

**23. What are the 12 pixel features in the severity model?**
R, G, B; H, S, V; L, a, b (Lab); and the R, G, B values of a blurred copy of the image to add a little neighbourhood context.

**24. How are feature importances in the risk module to be interpreted?**
As how much the model relied on each feature overall. They are not an explanation of a single prediction and do not prove causation.

## D. Datasets and results

**25. Which datasets did you use?**
PlantVillage (162,916 images, 14 crops, 38 classes), PlantDoc cleaned (2,549 images, 27 classes), a multimodal CSV (20,050 records) and an apple severity set (75 images with CVAT masks).

**26. Why is PlantDoc accuracy (51.44 %) so much lower than typical PlantVillage results?**
PlantVillage images are taken against plain backgrounds under controlled conditions; PlantDoc images are real field photos with clutter, lighting changes and small datasets per class. It shows that field conditions are much harder.

**27. Are the 51.44 % and 82.37 % results produced by this web application?**
No, they come from earlier experiments reported in the research. The web app shows them labelled that way. Models retrained with `train_models.py` report their own measured metrics.

**28. Why not just use the 82.37 % as the accuracy of the app?**
It is from a particular experiment and dataset, and a new model may differ. Quoting it for something it did not measure would be misleading.

**29. What are the limitations of only 75 severity images?**
The held-out test set is tiny (about 15 images), so error estimates are rough, and the model only knows apple leaves like those in the set.

**30. How could the results be validated better?**
Independent test sets, cross-dataset testing (train on one dataset, test on another), repeated or cross-validated splits, and real field trials.

## E. Implementation

**31. What happens if a trained model is missing?**
The module returns a clear "model not installed/trained" message (HTTP 503). It never produces a fake prediction or a formula-based score.

**32. How do you validate uploaded images?**
Check extension, non-empty file, that it decodes as a real image, a minimum size, and a maximum file size (8 MB). Invalid files give clear error messages.

**33. Why does the Risk form change depending on the model?**
The form is generated from the metadata saved at training time (feature names, ranges, categories), so it always matches the model's real inputs.

**34. What does the application do with inputs outside the training range?**
It still answers but shows a warning that the estimate may be unreliable, since random forests cannot extrapolate beyond what they have seen.

**35. How are images stored?**
They are not. The uploaded image is processed in memory; only a text summary of each result is saved in SQLite.

**36. Why is TensorFlow installed separately?**
It is large and supports only certain Python versions. Keeping it separate means the other modules still work if its installation fails.

**37. How did you test the project?**
27 automated tests (pages, upload validation, missing models, training and prediction on synthetic data, error handling, history) plus a real server start. Be honest that TensorFlow-based training and the Windows batch file need to be run once on your own computer, and that synthetic-data tests check code, not scientific accuracy.

## F. Reflection

**38. What are the main limitations of the project?**
No bundled models, limited and mostly lab-style data, small severity set, random-split evaluation, no field validation, general-only disease advice.

**39. What would you do next?**
Collect field images and masks, try a U-Net for severity, validate the risk model with real field and weather data, and test early-warning ability with a properly designed experiment.

**40. Can this replace an agronomist?**
No. It is decision-support. Diagnoses should be confirmed by experts, and treatments must follow local rules and product labels.
