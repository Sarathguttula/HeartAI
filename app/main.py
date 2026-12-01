
from pathlib import Path
import joblib

from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd

# Locate and load the trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "heart_model.pkl"

model = joblib.load(MODEL_PATH)

# Create API
app = FastAPI(
    title="HeartAI",
    description="Educational heart disease prediction research prototype",
    version="1.1.0"
)

# Input schema
class PatientData(BaseModel):
    age: int = Field(ge=1, le=120)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=0, le=3)
    trestbps: float = Field(gt=0)
    chol: float = Field(gt=0)
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    thalach: float = Field(gt=0)
    exang: int = Field(ge=0, le=1)
    oldpeak: float
    slope: int = Field(ge=0, le=2)
    ca: float = Field(ge=0, le=4)
    thal: int = Field(ge=0, le=3)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "HeartAI API is running",
        "status": "active"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# Explain prediction using Logistic Regression coefficients
def explain_prediction(input_data):

    preprocessing = model.named_steps["preprocessing"]
    classifier = model.named_steps["model"]

    transformed_data = preprocessing.transform(input_data)

    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    feature_names = preprocessing.get_feature_names_out()
    coefficients = classifier.coef_[0]

    contributions = transformed_data[0] * coefficients

    explanation = [
        {
            "feature": str(feature_names[i]),
            "contribution": round(float(contributions[i]), 4)
        }
        for i in range(len(feature_names))
    ]

    explanation.sort(
        key=lambda item: abs(item["contribution"]),
        reverse=True
    )

    return explanation[:5]


# Prediction endpoint
@app.post("/predict")
def predict_heart_disease(data: PatientData):

    input_data = pd.DataFrame([data.model_dump()])

    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    explanation = explain_prediction(input_data)

    return {
        "prediction": prediction,
        "probability": round(probability, 4),
        "interpretation": (
            "Model predicted disease presence"
            if prediction == 1
            else "Model predicted disease absence"
        ),
        "top_contributing_features": explanation,
        "disclaimer": (
            "Educational research prototype only. "
            "This output is not a medical diagnosis. "
            "Feature contributions describe model behavior, "
            "not medical causation."
        )
    }
