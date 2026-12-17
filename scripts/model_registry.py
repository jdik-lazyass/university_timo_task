
from pathlib import Path
import json
import shutil
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"

CURRENT_FILE = MODELS_DIR / "current.json"
PREVIOUS_FILE = MODELS_DIR / "previous.json"


def read_model_info(path):
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_model_info(path, info):
    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=4)

    temp_path.replace(path)


def promote_model(candidate_metadata_path):
    candidate = read_model_info(candidate_metadata_path)

    model_path = ROOT_DIR / candidate["model_path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Файл модели кандидата не найден: {model_path}"
        )

    current = read_model_info(CURRENT_FILE)

    # Сохраняем предыдущую production-версию.
    save_model_info(PREVIOUS_FILE, current)

    candidate["status"] = "production"
    save_model_info(CURRENT_FILE, candidate)

    print("Production-модель переключена.")
    print("Новая версия:", candidate["model_version"])
    print("Предыдущая версия:", current["model_version"])


def rollback_model():
    previous = read_model_info(PREVIOUS_FILE)

    model_path = ROOT_DIR / previous["model_path"]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Файл предыдущей модели не найден: {model_path}"
        )

    current = read_model_info(CURRENT_FILE)

    current["status"] = "candidate"
    previous["status"] = "production"

    save_model_info(PREVIOUS_FILE, current)
    save_model_info(CURRENT_FILE, previous)

    print("Откат выполнен.")
    print("Текущая production-версия:", previous["model_version"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Использование:\n"
            "  python scripts/model_registry.py promote путь_к_json\n"
            "  python scripts/model_registry.py rollback now"
        )
        sys.exit(1)

    action = sys.argv[1]

    if action == "promote":
        promote_model(ROOT_DIR / sys.argv[2])
    elif action == "rollback" and sys.argv[2] == "now":
        rollback_model()
    else:
        raise ValueError("Неизвестная команда.")
