
from pathlib import Path
import json

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

CANDIDATE_DIR = ROOT_DIR / "models" / "candidates"
VERSION = "hgb_candidate_20261217_201924"

COMPARISON_FILES = [
    CANDIDATE_DIR / f"{VERSION}_comparison.json",
    CANDIDATE_DIR / f"{VERSION}_extended_evaluation.json",
]

OUTPUT_FILE = CANDIDATE_DIR / f"{VERSION}_summary.csv"


def main():
    rows = []

    for file_path in COMPARISON_FILES:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if "test_batch" in data:
            batch_id = data["test_batch"]

            rows.append({
                "batch_id": batch_id,
                "model": "production_hgb_v1",
                **data["production_metrics"],
                "test_records": data["test_records"],
            })

            rows.append({
                "batch_id": batch_id,
                "model": "candidate",
                **data["candidate_metrics"],
                "test_records": data["test_records"],
            })

        else:
            for batch_id, result in data.items():
                rows.append({
                    "batch_id": batch_id,
                    "model": "production_hgb_v1",
                    **result["production_hgb_v1"],
                    "test_records": result["records_after_filter"],
                })

                rows.append({
                    "batch_id": batch_id,
                    "model": "candidate",
                    **result["candidate"],
                    "test_records": result["records_after_filter"],
                })

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("Сводная таблица сохранена:", OUTPUT_FILE)
    print()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
