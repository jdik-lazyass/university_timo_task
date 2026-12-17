
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.model_loader import load_model


app = FastAPI(
    title="Video Game Score Prediction API",
    description="API для прогнозирования оценок видеоигр",
    version="1.0.0",
)

FEATURE_COLUMNS = [
    "Platform",
    "Year_of_Release",
    "Genre",
    "Publisher",
    "Developer",
    "Rating",
]

MODEL = load_model()

class GameFeatures(BaseModel):
    Platform: str
    Year_of_Release: float | None = None
    Genre: str
    Publisher: str
    Developer: str
    Rating: str


@app.get("/health")
def health():
    from app.model_loader import get_current_model_info

    model_info = get_current_model_info()

    return {
        "status": "ok",
        "model": model_info["model_name"],
        "model_version": model_info["model_version"],
    }


@app.post("/predict")
def predict(data: GameFeatures):
    try:
        from app.model_loader import get_current_model_info

        model_info = get_current_model_info()

        features = pd.DataFrame(
            [data.model_dump()],
            columns=FEATURE_COLUMNS,
        )

        prediction = MODEL.predict(features)[0]

        return {
            "predicted_Critic_Score": round(float(prediction), 2),
            "model_version": model_info["model_version"],
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        )


@app.get("/metrics")
def get_metrics():
    metrics_file = (
        Path(__file__).resolve().parent.parent
        / "results"
        / "monitoring"
        / "metrics_history.csv"
    )

    if not metrics_file.exists():
        return {"metrics": []}

    df = pd.read_csv(metrics_file)
    return {"metrics": df.to_dict(orient="records")}
