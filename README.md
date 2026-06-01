# Task 4: Disease Prediction from Medical Data

**CodeAlpha ML Internship**

## Objective
Predict the likelihood of three diseases from patient data using classification algorithms.

## Diseases Covered

| # | Disease | Source | Samples | Features |
|---|---|---|---|---|
| 1 | Heart Disease | UCI ML Repository (id=45) | 303 | 13 |
| 2 | Diabetes | UCI ML Repository (id=34) | 768 | 8 |
| 3 | Breast Cancer | `sklearn.datasets` built-in | 569 | 30 |

> If the UCI repository is unreachable, synthetic datasets are auto-generated with matching shapes.

## Dataset Features

### Heart Disease (Cleveland)
`age`, `sex`, `cp` (chest pain type), `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal` → **target** (0=no disease, 1=disease)

### Diabetes (Pima Indians)
`pregnancies`, `glucose`, `blood_pressure`, `skin_thickness`, `insulin`, `bmi`, `diabetes_pedigree`, `age` → **outcome** (0=negative, 1=positive)

### Breast Cancer (Wisconsin)
30 tumor measurement features (mean, SE, worst of radius, texture, perimeter, area, smoothness, etc.) → **diagnosis** (benign / malignant)

## Models Used

| Model | Notes |
|---|---|
| Logistic Regression | max_iter=2000 |
| SVM | RBF kernel, probability=True |
| Random Forest | 200 estimators, max_depth=8 |
| XGBoost | 200 estimators, lr=0.05 (falls back to GradientBoosting if not installed) |

## Evaluation Strategy
- **5-Fold Stratified Cross-Validation** on the training set (ROC-AUC)
- **Hold-out test set** (20%) for final metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC

## How to Run

### 1. Install dependencies
```bash
pip install scikit-learn xgboost matplotlib seaborn ucimlrepo
```

### 2. Run the script
```bash
python task4_disease_prediction.py
```

## Outputs

| File | Description |
|---|---|
| `task4_heart_disease_results.png` | ROC curves, metrics, confusion matrix, feature importance |
| `task4_diabetes_results.png` | Same dashboard for diabetes |
| `task4_breast_cancer_results.png` | Same dashboard for breast cancer |
| `task4a_heart_disease.csv` | Heart disease dataset (CSV) |
| `task4b_diabetes.csv` | Diabetes dataset (CSV) |
| `task4c_breast_cancer.csv` | Breast cancer dataset (CSV) |

## Project Structure
```
task4_disease_prediction.py
task4a_heart_disease.csv
task4b_diabetes.csv
task4c_breast_cancer.csv
task4_heart_disease_results.png
task4_diabetes_results.png
task4_breast_cancer_results.png
README_task4_disease_prediction.md
```

## Expected Results (approximate)

| Disease | Best Model | F1-Score | ROC-AUC |
|---|---|---|---|
| Heart Disease | Random Forest / XGBoost | 0.82–0.88 | 0.90–0.94 |
| Diabetes | Random Forest / XGBoost | 0.72–0.78 | 0.82–0.88 |
| Breast Cancer | SVM / Logistic Regression | 0.95–0.98 | 0.98–0.99 |

## Demo Patient Risk Predictor
Each disease run ends with a demo that scores a single patient. Edit the `patient_values` array in `predict_patient_risk()` to test with real patient data.

## Requirements
```
numpy
pandas
scikit-learn
xgboost          (optional, falls back to GradientBoosting)
matplotlib
seaborn
ucimlrepo        (for real UCI datasets)
```
