# 🌱 AI-Based Crop Disease Severity Assessment and Early Risk Prediction Using Plant Health and Environmental Factors

An AI-powered research project that combines plant disease classification, disease severity assessment, and environmental risk prediction to support early identification of potential crop health problems.

## 📌 Project Overview

This research project aims to develop an AI-based system for identifying crop diseases, estimating disease severity, and predicting potential disease risks using plant health indicators and environmental factors.

The system combines image-based disease classification with environmental data analysis to provide useful insights into crop health.

## 🎯 Objectives

- Identify crop diseases using machine learning.
- Assess the severity of detected plant diseases.
- Analyze environmental factors affecting crop health.
- Predict potential crop disease risks at an early stage.
- Support data-driven agricultural decision-making.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Deep Learning / Image Processing:** Image-based machine learning and image processing
- **Web Framework:** Flask
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Model Storage:** Joblib
- **Version Control:** Git and GitHub LFS

## 📂 Project Structure

```text
AI-Crop-Disease-Assessment/
│
├── dataset/
│   ├── PlantVillage/
│   ├── PlantDoc/
│   └── Environmental Dataset/
│
├── documentation/
│
├── models/
│   ├── Disease Classification Model
│   └── Risk Prediction Model
│
├── outputs/
│
├── src/
│
├── app.py
├── README.md
└── requirements.txt
```

*Note: Folder names above describe the main project components. Refer to the actual repository for the complete file structure.*

## 🧠 Main Project Modules

### 1. Crop Disease Classification

- Image-based plant disease identification.
- Uses a custom Linear Support Vector Machine (SVM) model.
- Evaluated using a tomato disease image dataset.

### 2. Disease Severity Assessment

- Estimates disease severity using plant health and environmental indicators.
- Uses severity grades from Grade 0 to Grade 3.

### 3. Early Disease Risk Prediction

- Uses environmental parameters to estimate potential crop disease risk.
- Considers temperature, humidity, rainfall, soil moisture, and leaf wetness.

### 4. Web Application

- Flask-based application.
- Provides an interface for interacting with the developed prediction modules.

## 📊 Dataset Information

The research uses multiple datasets:

| Dataset | Description |
|---|---|
| PlantVillage | Crop disease image dataset |
| PlantDoc | Plant disease image dataset |
| Multimodal Dataset | Plant health and environmental information |
| Apple Dataset | Apple disease images and segmentation masks |

### Dataset Statistics

- PlantVillage: 162,916 records.
- PlantDoc: 2,549 cleaned images.
- Multimodal dataset: 20,050 records.
- Apple dataset: 75 images and masks.

## 📈 Experimental Results

The following results were obtained during model evaluation:

| Model / Experiment | Result |
|---|---:|
| Tomato disease classification (Linear SVM) | 95.56% accuracy |
| PlantDoc MobileNetV2 experiment | 51.44% accuracy |
| Environmental severity prediction (Random Forest) | 67.61% accuracy |
| Environmental severity macro F1-score | 65.13% |
| Initial risk model experiment | 82.37% accuracy |

**Important:** These are results from separate experiments and datasets. They should not be interpreted as a single combined model's performance.

## 🌿 Environmental Factors Considered

- Average temperature
- Relative humidity
- Rainfall accumulation
- Soil moisture
- Leaf wetness duration
- Crop type

## ⚙️ Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/ARPITA1877/AI-Crop-Disease-Assessment.git
```

### Step 2: Open the project directory

```bash
cd AI-Crop-Disease-Assessment
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

## ⚠️ Research Limitations

- Model performance depends on the quality and diversity of the datasets.
- PlantDoc classification performance requires further improvement.
- Environmental risk prediction is experimental and should not be treated as a confirmed disease diagnosis.
- The presymptomatic risk score is based on a formula and thresholds, not independently validated clinical or field evidence.
- Further field testing and validation are required before real-world agricultural deployment.

## 🔬 Future Scope

- Expand the crop disease image dataset.
- Improve disease classification performance.
- Integrate real-time weather information.
- Improve environmental risk prediction.
- Conduct field-level validation.
- Develop a mobile-friendly agricultural application.

## 👩‍💻 Research Authors

**Arpita Jogdand**  
**Yogita Patil**

MCA Final Year  
International Institute of Management Science, Chinchwad, Pune

### Research Guides

- Dr. Ashwini Brahme
- Prof. Yugandhara Patil

## 📜 Research and Academic Purpose

This project is developed as an academic research initiative focused on applying Artificial Intelligence and Machine Learning techniques to agricultural disease assessment and early risk prediction.

## 📄 License

This repository is intended for academic and research purposes. Please contact the authors before reusing research materials or datasets subject to third-party licenses.
