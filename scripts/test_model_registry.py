
from pathlib import Path
import json
import tempfile

import model_registry


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)


def main():
    with tempfile.TemporaryDirectory() as temp:
        temp_dir = Path(temp)

        models_dir = temp_dir / "models"
        models_dir.mkdir()

        model_file = models_dir / "candidate.joblib"
        model_file.write_bytes(b"test model")

        current_file = models_dir / "current.json"
        previous_file = models_dir / "previous.json"

        candidate_file = models_dir / "candidate.json"

        original = {
            "model_name": "HistGradientBoostingRegressor",
            "model_version": "hgb_v1",
            "model_path": "models/hgb_v1.joblib",
            "status": "production",
        }

        candidate = {
            "model_name": "HistGradientBoostingRegressor",
            "model_version": "hgb_test",
            "model_path": "models/candidate.joblib",
            "status": "candidate",
        }

        original_model = models_dir / "hgb_v1.joblib"
        original_model.write_bytes(b"production model")

        write_json(current_file, original)
        write_json(candidate_file, candidate)

        # Временно перенаправляем реестр в тестовую папку.
        model_registry.ROOT_DIR = temp_dir
        model_registry.CURRENT_FILE = current_file
        model_registry.PREVIOUS_FILE = previous_file

        model_registry.promote_model(candidate_file)

        promoted = json.loads(current_file.read_text(encoding="utf-8"))

        assert promoted["model_version"] == "hgb_test"
        assert promoted["status"] == "production"

        print("Переключение: OK")

        model_registry.rollback_model()

        rolled_back = json.loads(current_file.read_text(encoding="utf-8"))

        assert rolled_back["model_version"] == "hgb_v1"
        assert rolled_back["status"] == "production"

        print("Откат: OK")
        print("Тесты завершены успешно.")


if __name__ == "__main__":
    main()
