
from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

ROOT_DIR = Path(__file__).resolve().parents[1]

BASE_PATH = ROOT_DIR / "data" / "processed" / "base.csv"
BATCH_01_PATH = ROOT_DIR / "data" / "incoming" / "batch_01.csv"
PRODUCTION_PATH = ROOT_DIR / "models" / "versions" / "hgb_v1.joblib"

CANDIDATE_VERSION = "hgb_candidate_20261217_201924"
CANDIDATE_PATH = (
    ROOT_DIR / "models" / "candidates"
    / f"{CANDIDATE_VERSION}.joblib"
)

OUTPUT_PATH = (
    ROOT_DIR / "models" / "candidates"
    / f"{CANDIDATE_VERSION}_extended_evaluation.json"
)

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
    print("Загрузка моделей...")

    production = joblib.load(PRODUCTION_PATH)
    candidate = joblib.load(CANDIDATE_PATH)

    # Игры, использованные при обучении кандидата.
    base = pd.read_csv(BASE_PATH)
    batch_01 = pd.read_csv(BATCH_01_PATH)

    train = pd.concat([base, batch_01], ignore_index=True)
    train_names = set(train["Name"].dropna())

    results = {}

    for batch_id in ["batch_03", "batch_04"]:
        path = ROOT_DIR / "data" / "incoming" / f"{batch_id}.csv"
        test = pd.read_csv(path)

        test[TARGET_COLUMN] = pd.to_numeric(
            test[TARGET_COLUMN],
            errors="coerce",
        )

        test = test.dropna(subset=[TARGET_COLUMN]).copy()

        # Исключаем игры, уже встречавшиеся при обучении кандидата.
        before = len(test)
        test = test[
            ~test["Name"].isin(train_names)
        ].copy()

        if len(test) < 2:
            print(f"{batch_id}: недостаточно независимых записей.")
            continue

        X_test = test[FEATURE_COLUMNS]
        y_test = test[TARGET_COLUMN]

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

        results[batch_id] = {
            "records_before_filter": before,
            "records_after_filter": len(test),
            "excluded_records": before - len(test),
            "production_hgb_v1": production_metrics,
            "candidate": candidate_metrics,
        }

        print(f"\n{batch_id}")
        print("Независимых записей:", len(test))
        print("Production:", production_metrics)
        print("Candidate:", candidate_metrics)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print("\nРезультаты сохранены:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
