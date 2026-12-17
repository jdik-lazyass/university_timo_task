
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent

METRICS_FILE = (
    BASE_DIR
    / "results"
    / "monitoring"
    / "metrics_history.csv"
)

RUN_LOG_FILE = (
    BASE_DIR
    / "results"
    / "monitoring"
    / "run_log.csv"
)

PSI_FILE = (
    BASE_DIR
    / "results"
    / "monitoring"
    / "psi_summary.csv"
)

CANDIDATE_COMPARISON_FILE = (
    BASE_DIR
    / "models"
    / "candidates"
    / "hgb_candidate_20261217_201924_summary.csv"
)

st.set_page_config(
    page_title="Мониторинг ML-модели",
    page_icon="",
    layout="wide",
)

st.title("Мониторинг модели прогнозирования оценок видеоигр")

st.write(
    "Основная модель: "
    "tuned_HistGradientBoostingRegressor"
)

if RUN_LOG_FILE.exists():
    run_log = pd.read_csv(RUN_LOG_FILE)
else:
    run_log = pd.DataFrame()
    
if PSI_FILE.exists():
    psi_data = pd.read_csv(PSI_FILE)
else:
    psi_data = pd.DataFrame()
    
if not METRICS_FILE.exists():
    st.warning("История метрик пока отсутствует.")
else:
    metrics = pd.read_csv(METRICS_FILE)

    if metrics.empty:
        st.warning("История метрик пуста.")
    else:
        latest = metrics.iloc[-1]

        st.subheader("Последние показатели качества")

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE", f"{latest['MAE']:.4f}")
        col2.metric("RMSE", f"{latest['RMSE']:.4f}")
        col3.metric("R²", f"{latest['R2']:.4f}")
        
        if latest["MAE"] > 10:
            st.warning(
                f"MAE превышает допустимый порог 10. "
                f"Текущее значение: {latest['MAE']:.4f}"
            )
        else:
            st.success("MAE находится в допустимом диапазоне.")
            
        if latest["RMSE"] > 12.5:
            st.warning(
                f"RMSE превышает допустимый порог 12.5. "
                f"Текущее значение: {latest['RMSE']:.4f}"
            )
        else:
            st.success("RMSE находится в допустимом диапазоне.")
            
        if latest["R2"] < 0:
            st.error(
                f"R² отрицательный. "
                f"Текущее значение: {latest['R2']:.4f}. "
                "Модель показывает результат хуже базового прогноза."
            )
        else:
            st.success("R² неотрицательный.")

        st.subheader("Обработанные данные")

        col1, col2 = st.columns(2)

        col1.metric(
            "Всего записей",
            int(latest["total_records"]),
        )

        col2.metric(
            "Записей с известными оценками",
            int(latest["labeled_records"]),
        )
        
        st.subheader("Качество входных данных")

        if run_log.empty:
            st.warning("Журнал запусков пока отсутствует.")
        else:
            latest_run = run_log.iloc[-1]

            total = int(latest_run["total_records"])
            rejected = int(latest_run["rejected_records"])
            valid = int(latest_run["valid_records"])

            rejection_share = (
                rejected / total * 100
                if total > 0 else 0
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Проверено записей", total)
            col2.metric("Корректных записей", valid)
            col3.metric(
                "Отклонено записей",
                rejected,
                f"{rejection_share:.2f}%",
            )
            
        st.subheader("Технический мониторинг")

        col1, col2 = st.columns(2)

        col1.metric(
            "Время обработки последнего пакета",
            f"{latest_run['processing_seconds']:.4f} сек"
            if not run_log.empty else "Нет данных",
        )

        col2.metric(
            "Статус последнего запуска",
            latest_run["status"]
            if not run_log.empty else "Нет данных",
        )

        if not run_log.empty:
            st.write("История запусков пакетов")

            st.dataframe(
                run_log[
                    [
                        "batch_id",
                        "timestamp",
                        "status",
                        "total_records",
                        "rejected_records",
                        "processing_seconds",
                    ]
                ],
                use_container_width=True,
            )

        st.subheader("Мониторинг Data Drift (PSI)")

        if psi_data.empty:
            st.warning("Результаты PSI пока отсутствуют.")
        else:
            psi_display = psi_data.set_index("Feature")

            st.write(
                "PSI показывает изменение распределения признаков "
                "относительно исходных данных."
            )

            st.dataframe(
                psi_display.style.format("{:.4f}").map(
                    lambda value: (
                        "background-color: #ff9999"
                        if value > 0.25
                        else (
                            "background-color: #ffe699"
                            if value >= 0.10
                            else "background-color: #b7e1cd"
                        )
                    )
                ),
                use_container_width=True,
            )

            max_psi = psi_display.max().max()

            if max_psi > 0.25:
                st.error(
                    f"Обнаружен существенный дрейф данных. "
                    f"Максимальный PSI: {max_psi:.4f}"
                )
            elif max_psi >= 0.10:
                st.warning("Обнаружен умеренный дрейф данных.")
            else:
                st.success("Существенный дрейф данных не обнаружен.")
        
        st.subheader("История метрик")

        st.dataframe(
            metrics,
            use_container_width=True,
        )

        st.subheader("Изменение MAE по пакетам")

        chart_data = metrics.set_index("batch_id")[["MAE"]]
        st.line_chart(chart_data)
        
        st.subheader("Время обработки пакетов")

        if not run_log.empty:
            time_chart = run_log[
                run_log["status"] == "OK"
            ].set_index("batch_id")[["processing_seconds"]]

            st.line_chart(time_chart)
        
        st.subheader("Сравнение production-модели и кандидата")

        if CANDIDATE_COMPARISON_FILE.exists():
            comparison = pd.read_csv(CANDIDATE_COMPARISON_FILE)

            st.write(
                "Сравнение качества двух моделей на одинаковых "
                "размеченных записях тестовых пакетов."
            )

            st.dataframe(
                comparison,
                use_container_width=True,
            )

            comparison_chart = comparison.pivot(
                index="batch_id",
                columns="model",
                values="MAE",
            )

            st.write("Сравнение MAE по пакетам")
            st.line_chart(comparison_chart)

            st.write("Сравнение RMSE по пакетам")

            rmse_chart = comparison.pivot(
                index="batch_id",
                columns="model",
                values="RMSE",
            )

            st.line_chart(rmse_chart)

            st.write("Сравнение R² по пакетам")

            r2_chart = comparison.pivot(
                index="batch_id",
                columns="model",
                values="R2",
            )

            st.line_chart(r2_chart)

        else:
            st.warning(
                "Файл сравнения моделей пока отсутствует."
            )
