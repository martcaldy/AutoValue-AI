"""Локальная MLP-F. Проверка без fit через python -m src.mlp_store --verify."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings

import joblib
import numpy as np
import pandas as pd

from src.evaluate_mlp import prepare_training_data, validate_separation
from src.mlp_f import build_mlp_f
from src.persistence import MODELS, digest, predict, provenance, validation, versions, write_json
from src.splits import MODEL, ROOT, require, sha
from src.train_mlp import score

RUN = "20261223_094705_016710"
BUNDLE = MODELS / "mlp_f"
REPORT = ROOT / "docs/reports/model_review"
REFERENCE = ROOT / "artifacts/mlp_f_validation" / RUN / "validation_predictions.parquet"


def align(frame, ids, actual):
    require(frame.id.notna().all() and frame.id.is_unique and len(frame) == len(ids)
            and pd.Index(ids).is_unique and frame.id.isin(ids).all(), "Несовместимые ID")
    ordered = frame.set_index("id").loc[ids]
    require(np.array_equal(ordered.actual_price, actual), "Расхождение цен")
    pred = ordered.predicted_price.to_numpy(dtype=float)
    require(np.isfinite(pred).all(), "Некорректный прогноз")
    return pred


def read_info(folder):
    return json.loads((folder / "metadata.json").read_text(encoding="utf8"))


def load_mlp_f(folder=BUNDLE):
    """Загружать только собственные доверенные файлы."""
    info = read_info(folder)
    for key, expected in (("name","MLP-F"), ("run_id",RUN), ("features",list(MODEL)),
                          ("versions",versions())):
        require(info.get(key) == expected, f"Несовместимость {key}")
    with (folder / "model.joblib").open("rb") as stream:
        checksum = hashlib.file_digest(stream,"sha256").hexdigest()
        require(checksum == info.get("model_sha256"), "Ошибка model_sha256")
        stream.seek(0)
        return joblib.load(stream)


def sources():
    data = provenance()
    data["source_sha256"] = {s: sha(ROOT/"src"/s) for s in
        ("mlp.py","mlp_f.py","features.py","preprocessing.py","evaluate_mlp.py")}
    data["reference_sha256"] = sha(REFERENCE)
    return data


def compare_reference(model, keys, x, y):
    pred = predict(model, x)
    old = align(pd.read_parquet(REFERENCE), keys["id"].to_numpy(), y)
    delta = float(abs(pred-old).max())
    require(delta <= .01 and (pred>0).all(), f"Проверьте прогнозы MLP-F, максимум {delta}")
    return pred, delta


def parameters(net):
    return json.loads(json.dumps(net.get_params()))


def verify(folder):
    info = read_info(folder)
    require(info["data"] == sources(), "Изменились исходные файлы")
    model = load_mlp_f(folder)
    net = model.regressor_["regressor"]
    require(info["parameters"] == parameters(net) == parameters(
        build_mlp_f().regressor["regressor"]), "Изменились параметры")
    keys, x, y = validation()
    pred, delta = compare_reference(model, keys, x, y)
    require(info["prediction_sha256"] == digest(pred), "Прогнозы после загрузки изменились")
    require(info["validation"] == score(y,pred), "Метрики не совпадают")
    result = dict(verified_utc=datetime.now(timezone.utc).isoformat(), run_id=RUN,
                  count=len(y), exact_reload=True, max_diff_from_run_rub=delta,
                  prediction_sha256=digest(pred), model_sha256=info["model_sha256"])
    print(result, flush=True)
    return result


def export():
    data = sources()
    train_keys, train_x, train_y = prepare_training_data()
    keys, x, y = validation()
    validate_separation(train_keys["id"], keys["id"])
    require(len(train_y)==5000 and train_keys["date"].max()<keys["date"].min(), "Окна")
    model = build_mlp_f()
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        model.fit(train_x,train_y)
    net = model.regressor_["regressor"]
    require(net.n_iter_ == 24 and net.coefs_[0].shape[0] == 394, "Размерность MLP-F")
    pred, delta = compare_reference(model, keys, x, y)
    metrics = score(y,pred)
    original = json.loads((ROOT/"docs/reports/mlp_f_validation"/RUN/"metrics.json").read_text(
        encoding="utf8"))
    require(original["run_id"] == RUN, "Подмена запуска")
    np.testing.assert_allclose(net.loss_curve_, original["loss_curve"], rtol=1e-7)
    with TemporaryDirectory(dir=MODELS) as temp:
        stage = Path(temp)
        file = stage/"model.joblib"
        joblib.dump(model, file, compress=3)
        write_json(stage/"metadata.json", dict(name="MLP-F", run_id=RUN,
            created_utc=datetime.now(timezone.utc).isoformat(), target="price_RUB",
            transform="log1p + StandardScaler", features=list(MODEL), excluded=["listing_year"],
            input_width=394, epochs=net.n_iter_, parameters=parameters(net), versions=versions(),
            warnings=[str(w.message) for w in messages], data=data, train=score(train_y,model.predict(train_x)),
            validation=metrics, prediction_sha256=digest(pred), model_sha256=sha(file),
            max_diff_from_run_rub=delta))
        subprocess.run([sys.executable,"-B","-m","src.mlp_store","--stage",str(stage)],
                       cwd=ROOT, check=True)
        BUNDLE.mkdir(exist_ok=True)
        for name in ("model.joblib","metadata.json"):
            (stage/name).replace(BUNDLE/name)
        REPORT.mkdir(parents=True,exist_ok=True)
        (stage/"verification.json").replace(REPORT/"verification.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify",action="store_true")
    group.add_argument("--stage",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage:
        stage = args.stage.resolve()
        require(stage.parent == MODELS.resolve() and stage.name.startswith("tmp"), "Каталог")
        write_json(stage/"verification.json",verify(stage))
    elif args.verify:
        write_json(REPORT/"verification.json",verify(BUNDLE))
    else:
        export()

