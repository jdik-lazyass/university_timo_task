
from pathlib import Path
import sys
import json
from datetime import datetime

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from pipeline import create_pipeline


BASE_PATH = ROOT_DIR / "data" / "processed" / "base.csv"
BATCH_01_PATH = ROOT_DIR / "data" / "incoming" / "batch_01.csv"
TEST_PATH = ROOT_DIR / "data" / "incoming" / "batch_02.csv"

CANDIDATES_DIR = ROOT_DIR / "models" / "candidates"
PRODUCTION_MODEL_PATH = ROOT_DIR / "models" / "versions" / "hgb_v1.joblib"

FEATURE_COLUMNS = [
    "Platform",
    "Year_of_Release",
    "Genre",
    "Publisher",
    "Developer",
    "Rating",
]

TARGET_COLUMN = "Critic_Score"


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 4),
        "RMSE": round(mean_squared_error(y_true, y_pred) ** 0.5, 4),
        "R2": round(r2_score(y_true, y_pred), 4),
    }


def main():
    print("Загрузка данных...")

    base = pd.read_csv(BASE_PATH)
    batch_01 = pd.read_csv(BATCH_01_PATH)
    test = pd.read_csv(TEST_PATH)

    # Подготовка тестовой выборки.
    test[TARGET_COLUMN] = pd.to_numeric(
        test[TARGET_COLUMN],
        errors="coerce",
    )

    test = test.dropna(subset=[TARGET_COLUMN]).copy()

    # Объединение обучающих данных.
    train = pd.concat(
        [base, batch_01],
        ignore_index=True,
    )

    train[TARGET_COLUMN] = pd.to_numeric(
        train[TARGET_COLUMN],
        errors="coerce",
    )

    train = train.dropna(subset=[TARGET_COLUMN]).copy()

    # Исключение игр, присутствующих в тестовой выборке.
    test_names = set(test["Name"].dropna())

    train = train[
        ~train["Name"].isin(test_names)
    ].copy()

    print("Обучающих записей:", len(train))
    print("Тестовых записей:", len(test))

    if len(train) < 2 or len(test) < 2:
        raise ValueError("Недостаточно данных для обучения или оценки.")

    X_train = train[FEATURE_COLUMNS]
    y_train = train[TARGET_COLUMN]

    X_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN]

    # Обучение кандидата.
    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.1,
        max_leaf_nodes=15,
        min_samples_leaf=10,
        l2_regularization=5.0,
        random_state=42,
    )

    candidate = create_pipeline(model)
    candidate.fit(X_train, y_train)

    # Загрузка production-модели.
    production = joblib.load(PRODUCTION_MODEL_PATH)

    # Прогнозы на одной тестовой выборке.
    production_predictions = production.predict(X_test)
    candidate_predictions = candidate.predict(X_test)

    production_metrics = calculate_metrics(
        y_test,
        production_predictions,
    )

    candidate_metrics = calculate_metrics(
        y_test,
        candidate_predictions,
    )

    # Сохранение кандидата.
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = f"hgb_candidate_{timestamp}"

    model_path = CANDIDATES_DIR / f"{version}.joblib"
    metadata_path = CANDIDATES_DIR / f"{version}.json"
    comparison_path = CANDIDATES_DIR / f"{version}_comparison.json"

    joblib.dump(candidate, model_path)

    metadata = {
        "model_name": "HistGradientBoostingRegressor",
        "model_version": version,
        "model_path": str(model_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "training_records": len(train),
        "training_sources": [
            "data/processed/base.csv",
            "data/incoming/batch_01.csv",
        ],
        "test_source": "data/incoming/batch_02.csv",
        "test_records": len(test),
        "excluded_test_name_matches": len(test_names),
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "parameters": model.get_params(),
        "status": "candidate",
    }

    comparison = {
        "test_batch": "batch_02",
        "test_records": len(test),
        "production_model": "hgb_v1",
        "candidate_model": version,
        "production_metrics": production_metrics,
        "candidate_metrics": candidate_metrics,
        "candidate_better_MAE": (
            candidate_metrics["MAE"] < production_metrics["MAE"]
        ),
        "candidate_better_RMSE": (
            candidate_metrics["RMSE"] < production_metrics["RMSE"]
        ),
        "candidate_better_R2": (
            candidate_metrics["R2"] > production_metrics["R2"]
        ),
        "note": (
            "Production model was previously trained on base.csv. "
            "Therefore, this comparison is not a fully independent "
            "evaluation of the production model."
        ),
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=4)

    with open(comparison_path, "w", encoding="utf-8") as file:
        json.dump(comparison, file, ensure_ascii=False, indent=4)

    print("\nРезультаты сравнения:")
    print("Production hgb_v1:", production_metrics)
    print("Candidate:", candidate_metrics)

    print("\nКандидат сохранён:", model_path)
    print("Метаданные:", metadata_path)
    print("Сравнение:", comparison_path)


if __name__ == "__main__":
    main()
