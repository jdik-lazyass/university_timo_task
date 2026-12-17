
from pathlib import Path
import json
import sys

import joblib


BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
CURRENT_MODEL_FILE = BASE_DIR / "models" / "current.json"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def get_current_model_info():
    """Возвращает информацию о текущей production-модели."""

    if not CURRENT_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Файл конфигурации модели не найден: {CURRENT_MODEL_FILE}"
        )

    with open(CURRENT_MODEL_FILE, "r", encoding="utf-8") as file:
        model_info = json.load(file)

    model_path = BASE_DIR / model_info["model_path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {model_path}"
        )

    return model_info


def load_model():
    """Загружает текущую production-модель."""

    model_info = get_current_model_info()
    model_path = BASE_DIR / model_info["model_path"]

    return joblib.load(model_path)
