
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).with_name("heart-disease-model.joblib")


# Input features
class Features(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    Cholesterol: float = Field(ge=0)
    RestingBP: float = Field(ge=0)
    RestingECG: Literal["Normal", "ST", "LVH"]


# Prediction output
class Prediction(BaseModel):
    prediction: Literal["No", "Yes"]
    heart_disease_probability: float = Field(ge=0, le=1)


# Load trained model
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    title="Heart Disease Risk Predictor",
    description="Heart Disease Classification using Machine Learning",
    version="1.0"
)


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


# Health check
@app.get("/health")
def health():
    return {"status": "ok"}


# Prediction API
@app.post("/predict", response_model=Prediction)
def predict(features: Features) -> Prediction:
    try:
        frame = pd.DataFrame([features.model_dump()])

        model = app.state.model

        yes_column = list(model.classes_).index(1)

        score = float(
            model.predict_proba(frame)[0, yes_column]
        )

        return Prediction(
            prediction="Yes" if score >= 0.5 else "No",
            heart_disease_probability=score
        )

    except Exception:
        log.exception("Heart disease prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction unavailable"
        )
