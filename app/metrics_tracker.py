
from pathlib import Path
from datetime import datetime

import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


BASE_DIR = Path(__file__).resolve().parent.parent

METRICS_FILE = BASE_DIR / "results" / "monitoring" / "metrics_history.csv"


def calculate_batch_metrics(prediction_file):
    """Рассчитывает метрики качества по размеченным записям."""

    df = pd.read_csv(prediction_file)

    labeled = df.dropna(
        subset=["Critic_Score", "Predicted_Critic_Score"]
    )

    if len(labeled) < 2:
        raise ValueError("Недостаточно размеченных записей для расчёта метрик.")

    y_true = labeled["Critic_Score"]
    y_pred = labeled["Predicted_Critic_Score"]

    batch_id = df["batch_id"].iloc[0]
    model_version = df["model_version"].iloc[0]

    metrics = {
        "batch_id": batch_id,
        "model_version": model_version,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "total_records": len(df),
        "labeled_records": len(labeled),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }

    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

    new_row = pd.DataFrame([metrics])

    if METRICS_FILE.exists():
        history = pd.read_csv(METRICS_FILE)
        history = history[
            ~(
                (history["batch_id"] == batch_id)
                & (history["model_version"] == model_version)
            )
        ]
        history = pd.concat([history, new_row], ignore_index=True)
    else:
        history = new_row

    history.to_csv(METRICS_FILE, index=False, encoding="utf-8-sig")

    return metrics
