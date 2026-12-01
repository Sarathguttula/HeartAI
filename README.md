# ❤️ HeartAI: Explainable Heart Disease Prediction

An end-to-end machine learning project that predicts the presence of heart disease from clinical input features using Logistic Regression, with a FastAPI backend, Streamlit dashboard, and model-level explainability.

## Overview

HeartAI is an educational machine learning prototype developed to explore binary classification for heart disease prediction. The project combines data preprocessing, machine learning inference, API development, dashboard visualization, and explainability.

The application accepts clinical parameters, generates a model prediction, and displays contributing features to help users understand how the model produced its output.

**This project is for educational and research purposes only. It is not a medical diagnostic tool.**

## Features

- Binary heart disease prediction
- Logistic Regression classification model
- Scikit-learn preprocessing pipeline
- FastAPI REST API
- Streamlit interactive dashboard
- Model-level feature contribution explanations
- Input validation with Pydantic
- Probability output from the classifier
- Model performance visualization

## Architecture

```text
User Input
    │
    ▼
Streamlit Dashboard
    │
    ▼
FastAPI REST API
    │
    ▼
Scikit-learn Pipeline
    ├── Numerical preprocessing
    ├── Categorical preprocessing
    └── Logistic Regression
    │
    ▼
Prediction + Probability
    │
    ▼
Feature Contribution Explanation
```

## Machine Learning Pipeline

### Model

- **Algorithm:** Logistic Regression
- **Task:** Binary classification
- **Framework:** Scikit-learn

### Preprocessing

**Numerical features**
- Median imputation
- StandardScaler

**Categorical features**
- Most-frequent imputation
- OneHotEncoder

Preprocessing is integrated into the machine learning pipeline to maintain consistent transformations during inference.

### Input Features

| Feature | Description |
|---|---|
| age | Age |
| sex | Sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar |
| restecg | Resting ECG |
| thalach | Maximum heart rate |
| exang | Exercise-induced angina |
| oldpeak | ST depression |
| slope | ST segment slope |
| ca | Major vessels |
| thal | Thalassemia-related categorical variable |

## Explainable AI

HeartAI includes a model-level feature contribution explanation based on Logistic Regression coefficients and the transformed feature values.

The explanation feature:
- Uses the trained preprocessing pipeline.
- Retrieves transformed feature names.
- Computes feature-level contributions to the model's linear score.
- Displays the top contributing features for an individual prediction.

Positive contributions push the linear score toward class 1, while negative contributions push it toward class 0.

These contributions describe model behavior and do not represent medical causation.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- FastAPI
- Pydantic
- Uvicorn
- Streamlit
- Plotly
- Requests

## Project Structure

```text
HeartAi/
├── app/
│   └── main.py
├── frontend/
│   └── dashboard.py
├── model/
│   └── heart_model.pkl
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/HeartAi.git
cd HeartAi
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

### 1. Start the FastAPI backend

```bash
python -m uvicorn app.main:app --reload
```

API:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 2. Start the Streamlit dashboard

Open another terminal in the project folder:

```bash
streamlit run frontend/dashboard.py
```

The dashboard will open in your browser.

## Model Evaluation

The project dashboard displays the following evaluation metrics from the model evaluation results previously recorded in the project.

| Metric | Value |
|---|---:|
| Accuracy | 88.52% |
| ROC-AUC | 0.9665 |
| Precision | 0.84 |
| Recall | 0.93 |
| F1 Score | 0.88 |

*These values should be verified against the original evaluation outputs before treating them as final or reproducible results.*

## Limitations

- The model is an educational prototype.
- Performance depends on the training dataset and evaluation methodology.
- Predictions are not medical diagnoses.
- Feature contributions do not imply causation.
- The model has not been clinically validated.
- The application should not be used to make medical decisions.

## Future Improvements

- Deploy the API and dashboard.
- Improve model evaluation documentation.
- Add automated API tests.
- Improve accessibility and interface usability.
- Explore alternative explainability methods.

## Disclaimer

HeartAI is developed for educational and research purposes. It is not intended for diagnosis, treatment, prevention, or clinical decision-making. Consult qualified healthcare professionals for medical advice.

---

Developed as a machine learning portfolio project.
