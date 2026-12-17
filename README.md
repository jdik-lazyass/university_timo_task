# university_timo_task

[Ссылка на датасет](https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings?resource=download)

# Система прогнозирования оценок видеоигр

## 1. Описание проекта

Проект предназначен для прогнозирования пользовательских оценок видеоигр (`Critic_Score`) с использованием методов машинного обучения.

Система поддерживает:
- проверку качества входных данных;
- пакетную обработку CSV-файлов;
- прогнозирование оценок видеоигр;
- расчёт метрик качества модели;
- мониторинг Data Drift;
- получение прогнозов через REST API;
- визуализацию результатов в Dashboard;
- обучение и сравнение моделей-кандидатов.

В качестве production-модели используется `HistGradientBoostingRegressor`, сохранённая версия `hgb_v1`.

## 2. Используемые технологии

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Joblib
- FastAPI
- Uvicorn
- Streamlit
- Matplotlib
- SciPy

## 3. Структура проекта

```text
university_timo_task/
├── app/
│   ├── api.py
│   ├── batch_processor.py
│   ├── dashboard.py
│   ├── metrics_tracker.py
│   ├── model_loader.py
│   └── test_api.py
├── data/
│   ├── incoming/
│   ├── processed/
│   └── raw/
├── models/
│   ├── candidates/
│   ├── versions/
│   └── current.json
├── results/
│   ├── predictions/
│   └── monitoring/
├── scripts/
│   ├── features.py
│   ├── quality_checks.py
│   ├── pipeline.py
│   ├── model_registry.py
│   └── ...
├── requirements.txt
└── README.md
```

## 4. Установка и настройка

Для запуска проекта требуется Python версии 3.11.

Клонировать репозиторий:

```bash
git clone <URL-репозитория>
cd university_timo_task
```

Создать виртуальное окружение:

```bash
python -m venv .venv
```

Активировать окружение в Windows CMD:

```cmd
.venv\Scripts\activate
```

Установить зависимости:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Для запуска автоматических тестов дополнительно установить:

```bash
pip install pytest httpx
```

## 5. Запуск пакетной обработки

Новые CSV-файлы необходимо разместить в каталоге `data/incoming/`.

Пример обработки пакета:

```bash
python -c "from app.batch_processor import process_batch; print(process_batch('data/incoming/batch_01.csv'))"
```

В процессе обработки выполняются проверка качества данных, прогнозирование и расчёт метрик при наличии фактических оценок.

Результаты сохраняются в каталоге `results/`.

## 6. Запуск REST API

Запустить API:

```bash
python -m uvicorn app.api:app --reload
```

После запуска доступны следующие endpoints:

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | `/health` | Проверка состояния сервиса и версии модели |
| POST | `/predict` | Получение прогноза оценки игры |
| GET | `/metrics` | Получение истории метрик |

Интерактивная документация Swagger:

```text
http://127.0.0.1:8000/docs
```

Для получения прогноза необходимо отправить JSON с признаками игры: `Platform`, `Year_of_Release`, `Genre`, `Publisher`, `Developer`, `Rating`.

## 7. Запуск Dashboard

В отдельном терминале выполнить:

```bash
streamlit run app/dashboard.py
```

После запуска панель мониторинга доступна по адресу:

```text
http://localhost:8501
```

Dashboard отображает показатели качества модели, результаты проверки входных данных, PSI, время обработки пакетов и сравнение production-модели с кандидатом.

## 8. Запуск тестов

Для проверки API выполнить:

```bash
pytest app/test_api.py -v
```

Тесты проверяют:
- доступность endpoint `/health`;
- получение прогноза через `/predict`;
- получение истории метрик через `/metrics`.

## 9. Версионирование модели

Текущая production-модель определяется файлом:

```text
models/current.json
```

Файл содержит название модели, её версию, путь к файлу модели и основные показатели качества.

Production-модель хранится в:

```text
models/versions/hgb_v1.joblib
```

Модели-кандидаты и результаты их сравнительной оценки хранятся отдельно в `models/candidates/`.

## 10. Хранение результатов

Основные результаты работы системы размещаются в каталоге `results/`:

- `predictions/` — результаты пакетного прогнозирования;
- `monitoring/metrics_history.csv` — история метрик качества;
- `monitoring/run_log.csv` — журнал запусков обработки;
- `monitoring/psi_results.csv` и `monitoring/psi_summary.csv` — результаты анализа Data Drift.

## 11. Примечания

Для корректной работы проекта необходимо сохранить структуру каталогов и наличие production-модели, указанной в `models/current.json`.

Входные данные должны соответствовать ожидаемой структуре CSV-файлов и содержать необходимые признаки для прогнозирования.