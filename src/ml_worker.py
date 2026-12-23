"""Local diagnostics and controlled retraining for AutoValue Airflow."""
import hmac
import json
import logging
from logging.handlers import RotatingFileHandler
from importlib.metadata import version
import re
from threading import Lock
from time import perf_counter

from flask import Flask, request, g
from src.splits import ROOT, DIR, load_features, sha, require
from src.drift import numeric_drift, simulate_mileage_drift, validate_ids, MILEAGE_SHIFT
from src.registry_rules import TRACKING_URI, MODEL_NAME

KEY = ROOT/"artifacts/worker/token"
LOG = logging.getLogger("autovalue.worker")


def check_manifest():
    from src.ab_replay import MANIFEST
    require(sha(DIR/"data_manifest.json")==MANIFEST,"unexpected dataset")


def drift_check(simulated):
    check_manifest()
    ref, x = load_features("reference")
    cur, y = load_features("control")
    validate_ids(ref["id"].to_numpy(),cur["id"].to_numpy())
    data = y.select("km","vehicle_age").to_pandas()
    if simulated:
        data = simulate_mileage_drift(data)
    result = numeric_drift(x["km"].to_numpy(),data["km"])
    return dict(result,simulated=simulated,shift_km=MILEAGE_SHIFT if simulated else 0)


def registry_check():
    from mlflow.tracking import MlflowClient
    from src.release_ab import state, AFTER, OUT, DIGEST
    from src.ab_final import RESULT
    check_manifest()
    receipt = json.loads((OUT/"release.json").read_text("utf8"))
    require(sha(RESULT)==DIGEST==receipt["intent"]["result_sha256"],"result changed")
    pair = json.loads(RESULT.read_text("utf8"))["models"]
    require(pair==receipt["intent"]["versions"],"unexpected model pair")
    client = MlflowClient(tracking_uri=TRACKING_URI,registry_uri=TRACKING_URI)
    stages = state(client,pair)
    require(stages==AFTER==receipt["after"],"registry changed")
    return dict(model=MODEL_NAME,production=pair["B"]["version"],stages=stages,
                pycaret=version("pycaret"),mlflow=version("mlflow"))


def create_app(token, jobs=None):
    if not re.fullmatch("[0-9a-f]{64}",token):
        raise ValueError("Invalid worker credential")
    if jobs is None:
        from src.monitor_train import preflight,fit_job,quality,stage
        from src import evaluate_ab
        jobs = dict(ab_ready=evaluate_ab.ready,ab_audit=evaluate_ab.audit,
                    ab_decision=evaluate_ab.evaluate,ab_registry=evaluate_ab.registry,
                    preflight=preflight,train=fit_job,quality=quality,stage=stage,
                    registry=registry_check,control=lambda:drift_check(False),
                    simulated=lambda:drift_check(True))
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024
    lock = Lock()

    @app.before_request
    def start():
        g.started = perf_counter()
        g.operation = request.endpoint or "unknown"

    @app.after_request
    def record(response):
        LOG.info("operation=%s status=%d elapsed_ms=%.1f",g.operation,response.status_code,
                 1000*(perf_counter()-g.started))
        return response

    @app.get("/health")
    def health():
        return dict(service="autovalue-worker",ok=True)

    @app.post("/jobs/<name>")
    def run(name):
        auth = request.headers.get("Authorization","").encode()
        if not hmac.compare_digest(auth,("Bearer "+token).encode()):
            return {"error":"unauthorized"},401
        if name not in jobs:
            return {"error":"unsupported"},404
        g.operation = name
        if request.query_string or request.get_data():
            return {"error":"unexpected parameters"},400
        if not lock.acquire(blocking=False):
            return {"error":"busy"},409
        try:
            result = jobs[name]()
            LOG.info("completed=%s result=%s",name,json.dumps(result,allow_nan=False))
            return dict(operation=name,result=result)
        except Exception:
            LOG.exception("failed=%s",name)
            return {"error":"operation failed"},503
        finally:
            lock.release()
    return app


if __name__=="__main__":
    from waitress import serve
    folder = ROOT/"logs"
    folder.mkdir(exist_ok=True)
    handler = RotatingFileHandler(folder/"ml_worker.log",maxBytes=2_000_000,
                                  backupCount=3,encoding="utf8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    serve(create_app(KEY.read_text("ascii").strip()),host="127.0.0.1",port=5057,
          threads=3,channel_timeout=1200,max_request_body_size=1024)


