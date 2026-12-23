"""Local synthetic traffic only. Start with python -m src.car_api."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import math
import random
import re
import sqlite3
from time import perf_counter

from flask import Flask, g, request, abort
from werkzeug.exceptions import HTTPException

from src.features import ROOT, manual, model_matrix
from src.registry_rules import MODEL_NAME, TRACKING_URI, expected_stage

DB = ROOT / "artifacts/router/demo.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
 experiment_id TEXT PRIMARY KEY, share_a INTEGER NOT NULL, versions TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assignments (
 experiment_id TEXT REFERENCES series, user_id TEXT, position INTEGER, arm TEXT,
 PRIMARY KEY(experiment_id,user_id), UNIQUE(experiment_id,position));
CREATE TABLE IF NOT EXISTS predictions (
 experiment_id TEXT, request_id TEXT, user_id TEXT, features TEXT, arm TEXT,
 version TEXT, price_rub REAL, created_at TEXT, latency_ms REAL,
 PRIMARY KEY(experiment_id,request_id),
 FOREIGN KEY(experiment_id,user_id) REFERENCES assignments);
CREATE TABLE IF NOT EXISTS feedback (
 experiment_id TEXT, request_id TEXT, actual_price REAL, error_rub REAL,
 simulated_hit INTEGER, created_at TEXT, PRIMARY KEY(experiment_id,request_id),
 FOREIGN KEY(experiment_id,request_id) REFERENCES predictions);
CREATE TABLE IF NOT EXISTS events (
 created_at TEXT, endpoint TEXT, experiment_id TEXT, request_id TEXT,
 status INTEGER, duration_ms REAL, result TEXT);
"""


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def transaction(path):
    with closing(sqlite3.connect(path, timeout=15)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db


def body(required, optional=()):
    data = request.get_json(silent=True)
    if (not isinstance(data, dict) or not set(required) <= data.keys()
            or data.keys() - set(required) - set(optional)):
        abort(400, "invalid_fields")
    for name in ("experiment_id", "request_id", "user_id"):
        if name in data:
            value = data[name]
            pattern = r"demo-[A-Za-z0-9_-]{1,55}" if name == "experiment_id" else r"[A-Za-z0-9_-]{1,64}"
            if not isinstance(value, str) or not re.fullmatch(pattern, value):
                abort(400, "invalid_id")
    g.exp, g.rid = data["experiment_id"], data["request_id"]
    return data


def inputs(car):
    if not isinstance(car, dict) or any(isinstance(v, str) and len(v) > 90 for v in car.values()):
        abort(400, "invalid_car")
    for k in ("generation", "restyling"):
        v = car.get(k)
        if v is not None and (type(v) is not int or not 0 <= v <= 10000):
            abort(400, "invalid_car")
    try:
        frame = model_matrix(manual(car))
        encoded = json.dumps(frame.row(0, named=True), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        abort(400, "invalid_car")
    return frame, encoded


def assign(db, exp, uid, share, pair):
    db.execute("INSERT OR IGNORE INTO series VALUES (?,?,?)", (exp, share, pair))
    row = db.execute("SELECT * FROM series WHERE experiment_id=?", (exp,)).fetchone()
    if row["share_a"] != share or row["versions"] != pair:
        abort(409, "series_config_changed")
    old = db.execute("SELECT arm FROM assignments WHERE experiment_id=? AND user_id=?",
                     (exp, uid)).fetchone()
    if old:
        return old["arm"]
    pos = db.execute("SELECT count(*) FROM assignments WHERE experiment_id=?", (exp,)).fetchone()[0]
    block = ["A"] * (share // 5) + ["B"] * (20 - share // 5)
    random.Random(f"42:{exp}:{pos // 20}").shuffle(block)
    arm = block[pos % 20]
    db.execute("INSERT INTO assignments VALUES (?,?,?,?)", (exp, uid, pos, arm))
    return arm


def create_app(path, versions, predict):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16384
    app.json.ensure_ascii = False
    pair = json.dumps(versions, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)

    @app.before_request
    def start():
        g.started = perf_counter()
        g.result = "ok"

    @app.errorhandler(HTTPException)
    def invalid(error):
        g.result = error.description if error.code in (400, 409, 503) else error.name
        return {"error": g.result}, error.code

    @app.errorhandler(Exception)
    def failed(error):
        g.result = type(error).__name__
        app.logger.error("request failed: %s", g.result)
        return {"error": "internal_error"}, 500

    @app.after_request
    def log(response):
        try:
            with transaction(path) as db:
                db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?)", (
                    now(), request.endpoint, g.get("exp"), g.get("rid"), response.status_code,
                    round((perf_counter()-g.started)*1000, 3), g.result))
        except sqlite3.Error:
            app.logger.error("SQLite event write failed")
        return response

    @app.get("/health")
    def health():
        return {"mode": "synthetic", "model": MODEL_NAME, "versions": versions}

    @app.post("/predict")
    def estimate():
        data = body(("experiment_id", "request_id", "user_id", "car"), ("share_a",))
        share = data.get("share_a", 50)
        if type(share) is not int or share not in (50, 70):
            abort(400, "invalid_share")
        frame, encoded = inputs(data["car"])
        uid = data["user_id"]
        key = (g.exp, g.rid)
        query = "SELECT * FROM predictions WHERE experiment_id=? AND request_id=?"
        with transaction(path) as db:
            arm = assign(db, g.exp, uid, share, pair)
            row = db.execute(query, key).fetchone()
            if row:
                if row["user_id"] != uid or row["features"] != encoded:
                    abort(409, "request_conflict")
                g.result = "replay"
            else:
                price = float(predict(arm, frame))
                if not math.isfinite(price) or round(price, 2) <= 0:
                    abort(503, "invalid_prediction")
                db.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)",
                           (*key, uid, encoded, arm, versions[arm], round(price, 2), now(),
                            round((perf_counter()-g.started)*1000, 3)))
                row = db.execute(query, key).fetchone()
        return dict(experiment_id=g.exp, request_id=g.rid, group=row["arm"],
                    version=row["version"], price_rub=row["price_rub"],
                    latency_ms=row["latency_ms"], synthetic=True)

    @app.post("/feedback")
    def feedback():
        data = body(("experiment_id", "request_id", "actual_price"))
        actual = data["actual_price"]
        if type(actual) not in (int, float) or not 0 < actual <= 1e12:
            abort(400, "invalid_price")
        key = (g.exp, g.rid)
        with transaction(path) as db:
            row = db.execute("SELECT * FROM predictions WHERE experiment_id=? AND request_id=?", key).fetchone()
            if not row:
                abort(404)
            existing = db.execute("SELECT * FROM feedback WHERE experiment_id=? AND request_id=?", key).fetchone()
            error = round(row["price_rub"] - actual, 2)
            hit = abs(error) <= .15 * actual
            if existing:
                if existing["actual_price"] != actual:
                    abort(409, "feedback_conflict")
                g.result = "replay"
            else:
                db.execute("INSERT INTO feedback VALUES (?,?,?,?,?,?)", (*key, actual, error, int(hit), now()))
        return dict(experiment_id=g.exp, request_id=g.rid, group=row["arm"],
                    version=row["version"], simulated_hit=hit, error_rub=error, synthetic=True)

    @app.get("/stats/<experiment_id>")
    def stats(experiment_id):
        with transaction(path) as db:
            rows = db.execute("""
                SELECT arm,version,count(DISTINCT user_id) users,count(*) predictions,
                count(f.actual_price) labels, sum(f.simulated_hit) hits
                FROM predictions p LEFT JOIN feedback f USING(experiment_id,request_id)
                WHERE experiment_id=? GROUP BY arm,version ORDER BY arm
            """, (experiment_id,)).fetchall()
        if not rows:
            abort(404)
        g.exp = experiment_id
        return dict(experiment_id=g.exp, synthetic=True, groups=[dict(r) for r in rows],
                    users=sum(r["users"] for r in rows),
                    pending=sum(r["predictions"]-r["labels"] for r in rows))

    return app


def registry_app():
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    from pycaret.regression import RegressionExperiment
    from src.pycaret_compare import forecast
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    client = MlflowClient()
    snapshot = json.loads((ROOT / "docs/reports/registry/verification.json").read_text("utf8"))
    items = client.search_model_versions(f"name='{MODEL_NAME}'")
    models, versions = {}, {}
    for arm in ("A", "B"):
        expected = snapshot["models"][arm]
        # Synthetic replay keeps the original arm identities after promotion.
        stage = expected_stage(arm)
        receipt = ROOT / "docs/reports/ab_release/release.json"
        if receipt.exists():
            report = json.loads(receipt.read_text("utf8"))
            if (report["after"] != {"A":"Archived","B":"Production"}
                    or report["intent"]["experiment_id"] != "car-ab-v1"
                    or not report["production_check"]["ok"]):
                raise RuntimeError("Unexpected release receipt")
            stage = report["after"][arm]
        active = [v for v in items if v.current_stage == stage
                  and str(v.version) == expected["version"]]
        if len(active) != 1:
            raise RuntimeError("Expected the verified demo version and stage")
        v = active[0]
        if (v.status != "READY" or v.run_id != expected["run_id"]
                or str(v.version) != expected["version"] or v.tags.get("role") != arm
                or v.tags.get("source_sha256") != expected["source_sha256"]):
            raise RuntimeError("Registry differs from the verified pair")
        versions[arm] = str(v.version)
        models[arm] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{v.version}")
        print(arm, v.current_stage, v.version, v.run_id)
    experiment = RegressionExperiment()
    def predict(arm, frame):
        return forecast(experiment, models[arm], frame.to_pandas())[0]
    return create_app(DB, versions, predict)


if __name__ == "__main__":
    from waitress import serve
    serve(registry_app(), host="127.0.0.1", port=5056, threads=4)


