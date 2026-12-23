"""Локальные конвейеры Ridge. Запуск из корня через python -m src.persistence."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from src.splits import DIR, MODEL, ROOT, load_features, require, sha
from src.temporal_analysis import (
    calculate_temporal_metrics, load_period_targets, train_models, verify_validation,
)

MODELS = ROOT / "models"
REPORT = ROOT / "docs/reports/model_persistence/verification.json"
NAMES = {"ridge": "Ridge", "ridge_log": "Ridge Log"}


def versions():
    packages = ("joblib", "numpy", "scipy", "scikit-learn", "pandas", "polars", "pyarrow")
    return {"python": platform.python_version(), **{k: version(k) for k in packages}}


def write_json(path, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)
                    + "\n", encoding="utf8")


def digest(predictions):
    values = np.asarray(predictions, dtype="<f8")
    require(values.ndim == 1 and np.isfinite(values).all(), "Некорректный прогноз")
    return hashlib.sha256(values.tobytes()).hexdigest()


def provenance():
    manifest = json.loads((DIR / "data_manifest.json").read_text(encoding="utf8"))
    for file, expected in manifest["inputs"].items():
        require(sha(ROOT / file) == expected, f"Изменился файл {file}")
    return {
        "version": manifest["version"], "seed": manifest["seed"],
        "inputs": manifest["inputs"],
        "splits": {s: manifest["files"][s] for s in ("train_initial_5000", "validation")},
        "source_sha256": {s: sha(ROOT / "src" / s)
                          for s in ("features.py", "preprocessing.py", "baseline.py")},
    }


def save(root, name, model, data, metrics, predictions):
    require(name in NAMES, "Неизвестная модель")
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.joblib"
    log = name == "ridge_log"
    pipeline = model.regressor_ if log else model
    params = pipeline["regressor"].get_params()
    joblib.dump(model, path, compress=3)
    write_json(folder / "metadata.json", {
        "name": name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "target": "price_RUB", "log_target": log, "parameters": params,
        "features": list(MODEL), "versions": versions(), "data": data,
        "validation": metrics, "prediction_sha256": digest(predictions),
        "model_sha256": sha(path),
    })


def metadata(root, name):
    require(name in NAMES, "Неизвестная модель")
    return json.loads((root / name / "metadata.json").read_text(encoding="utf8"))


def load_model(name, root=MODELS):
    """Только для собственных файлов. Хеш защищает от случайной порчи."""
    info = metadata(root, name)
    for key, expected in (("name", name), ("features", list(MODEL)),
                          ("versions", versions()), ("log_target", name == "ridge_log")):
        require(info.get(key) == expected, f"Несовместимое поле {key}")
    path = root / name / "model.joblib"
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        require(checksum == info["model_sha256"], "Нарушена целостность модели")
        stream.seek(0)
        return joblib.load(stream)


def validation():
    keys, x = load_features("validation")
    require(len(keys) == 207195, "Неверный размер validation")
    return keys, x, load_period_targets(keys, "validation")


def predict(model, x):
    return np.concatenate([model.predict(batch) for batch in x.iter_slices(10000)])


def verify(root):
    """Заново загрузить конвейеры без обучения и сверить с двумя эталонами."""
    data = provenance()
    keys, x, actual = validation()
    results = {}
    for name, title in NAMES.items():
        info = metadata(root, name)
        require(info["data"] == data, "Изменились данные или исходный код")
        model = load_model(name, root)
        pred = predict(model, x)
        require(digest(pred) == info["prediction_sha256"], "Прогноз изменился")
        verify_validation(keys, actual, pred, title)
        metrics = calculate_temporal_metrics(actual, pred)
        require(metrics == info["validation"], "Метрики изменились")
        results[name] = {
            "model_sha256": info["model_sha256"], "prediction_sha256": digest(pred),
            "exact_reload": True, "matches_8_1_5": True, "validation": metrics,
        }
        print(f"{title}: {len(pred)} совпадений, MAE {metrics['MAE']:.2f} RUB")
    return {"verified_utc": datetime.now(timezone.utc).isoformat(), "models": results}


def export():
    data = provenance()
    models = train_models()
    keys, x, actual = validation()
    MODELS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as tmp:
        stage = Path(tmp)
        for name, title in NAMES.items():
            model = models[title]
            pred = predict(model, x)
            verify_validation(keys, actual, pred, title)
            save(stage, name, model, data, calculate_temporal_metrics(actual, pred), pred)
        # Временная папка содержит только что созданные локальные файлы.
        subprocess.run([sys.executable, "-B", "-m", "src.persistence",
                        "--check-stage", str(stage)], cwd=ROOT, check=True)
        for name in NAMES:
            target = MODELS / name
            target.mkdir(exist_ok=True)
            for filename in ("model.joblib", "metadata.json"):
                (stage / name / filename).replace(target / filename)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        (stage / "verification.json").replace(REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--verify", action="store_true", help="Проверка без обучения")
    options.add_argument("--check-stage", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_stage:
        stage = args.check_stage.resolve()
        require(stage.parent == MODELS.resolve() and stage.name.startswith("tmp"),
                "Недопустимый каталог")
        write_json(stage / "verification.json", verify(stage))
    elif args.verify:
        write_json(REPORT, verify(MODELS))
    else:
        export()


if __name__ == "__main__":
    main()

