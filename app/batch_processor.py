
from pathlib import Path
from datetime import datetime
import time

import pandas as pd

from scripts.quality_checks import validate_batch
from app.model_loader import load_model, get_current_model_info
from app.metrics_tracker import calculate_batch_metrics


BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_COLUMNS = [
    "Platform",
    "Year_of_Release",
    "Genre",
    "Publisher",
    "Developer",
    "Rating",
]

RUN_LOG = BASE_DIR / "results" / "monitoring" / "run_log.csv"


def process_batch(input_file):
    """Проверяет и обрабатывает CSV-пакет, сохраняя прогнозы и журнал."""

    start_time = time.perf_counter()

    input_path = Path(input_file)

    if not input_path.is_absolute():
        input_path = BASE_DIR / input_path

    batch_id = input_path.stem
    total_records = 0
    valid_records = 0
    rejected_records = 0
    quality_status = "NOT_CHECKED"
    output_file = ""
    error_message = ""
    status = "ERROR"

    try:
        if not input_path.exists():
            raise FileNotFoundError(
                f"Файл пакета не найден: {input_path}"
            )

        df = pd.read_csv(input_path)
        total_records = len(df)

        cleaned_df, quality_report = validate_batch(df)

        quality_status = quality_report["status"]
        valid_records = quality_report["valid"]
        rejected_records = quality_report["rejected"]

        if cleaned_df is None or quality_status == "ERROR":
            raise ValueError(
                f"Пакет не прошёл проверку качества: {quality_report}"
            )

        df = cleaned_df

        missing_columns = [
            col for col in FEATURE_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Отсутствуют обязательные признаки: {missing_columns}"
            )

        model_info = get_current_model_info()
        model = load_model()
        predictions = model.predict(df[FEATURE_COLUMNS])

        result = df.copy()
        result["Predicted_Critic_Score"] = predictions
        result["batch_id"] = batch_id
        result["model_version"] = model_info["model_version"]

        output_dir = BASE_DIR / "results" / "predictions"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{batch_id}_predictions.csv"
        result.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
        )
        
        labeled_records = result["Critic_Score"].notna().sum()

        if labeled_records >= 2:
            metrics = calculate_batch_metrics(output_path)

            print(
                "Метрики пакета:",
                f"MAE={metrics['MAE']:.4f},",
                f"RMSE={metrics['RMSE']:.4f},",
                f"R2={metrics['R2']:.4f}",
            )
        else:
            print(
                "Метрики не рассчитаны: "
                "недостаточно записей с известными оценками."
            )

        output_file = str(output_path)
        status = "WARNING" if quality_status == "WARNING" else "OK"

        return output_path, len(result)

    except Exception as error:
        error_message = str(error)
        raise

    finally:
        processing_time = round(
            time.perf_counter() - start_time, 4
        )

        RUN_LOG.parent.mkdir(parents=True, exist_ok=True)

        log_entry = pd.DataFrame([{
            "batch_id": batch_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "status": status,
            "quality_status": quality_status,
            "total_records": total_records,
            "valid_records": valid_records,
            "rejected_records": rejected_records,
            "processing_seconds": processing_time,
            "output_file": output_file,
            "error": error_message,
        }])

        if RUN_LOG.exists():
            history = pd.read_csv(RUN_LOG)
            history = pd.concat(
                [history, log_entry],
                ignore_index=True,
            )
        else:
            history = log_entry

        history.to_csv(
            RUN_LOG,
            index=False,
            encoding="utf-8-sig",
        )
