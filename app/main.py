# Creating an importable Python file
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.predictor import Predictor


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "mau_tree_loss_pipeline.joblib"
)

# Load once when this module is initialized.
predictor = Predictor(MODEL_PATH)

app = FastAPI(title="Mau Forest 2025 Tree-Loss API")


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]]


@app.get("/")
def home():
    return {
        "message": "Mau Forest 2025 tree-loss prediction API",
        "labels": {"0": "No loss", "1": "Loss"}
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionRequest):
    try:
        return predictor.predict(payload.records)
    except (ValueError, OverflowError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error
