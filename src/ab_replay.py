"""One fixed, accelerated HTTP replay of car-ab-v1."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
import random
import secrets
from threading import Thread
from time import perf_counter

from flask import Flask, abort, request, g
import polars as pl
from src.car_api import SCHEMA, transaction, now, assign
from src.splits import ROOT, DIR, FEATURES, INPUT, MODEL, require, sha, window

DB = ROOT / "artifacts/router/ab.sqlite"
REPORT = ROOT / "docs/reports/ab_replay/completeness.json"
EXP = "car-ab-v1"
PAIR = {"A":"1", "B":"2"}
PLAN = "eab6e6b6df7f3932cf0630169d0fab35a0127cabcdf140d3b5b3b3b30836363b"
MANIFEST = "3a6f464ced391a6bc2d4c8ca28d76fe084c8165d850c61f849e2263485e9d326"
START = datetime.fromisoformat("2025-05-01T00:00:00+05:00")


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)


def stamp(i):
    return (START + timedelta(seconds=i*216)).isoformat()


def build_app(path, rows, size, predict, token):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2_000_000
    index = {r["request_id"]:i for i,r in enumerate(rows)}
    require(len(index)==len(rows) and size%20==0 and len(rows)%size==0, "invalid cohort")
    with transaction(path) as db:
        db.executescript(SCHEMA + """
        CREATE TABLE IF NOT EXISTS timing (
        request_id TEXT PRIMARY KEY, listing_date TEXT, simulated_at TEXT, plan_hash TEXT);
        """)

    @app.before_request
    def check():
        g.start = perf_counter()
        g.utc = now()
        if request.headers.get("Authorization") != token:
            abort(403)
        data = request.get_json(silent=True)
        if (not isinstance(data, dict) or set(data)!={"experiment_id","rows"}
                or data["experiment_id"]!=EXP or not isinstance(data["rows"],list)
                or len(data["rows"])!=size):
            abort(400)
        g.part = data["rows"]
        if any(not isinstance(r,dict) or not isinstance(r.get("request_id"),str)
               or r["request_id"] not in index for r in g.part):
            abort(400)
        g.offset = index[g.part[0]["request_id"]]
        if g.offset%size or any(index[r["request_id"]]!=g.offset+i for i,r in enumerate(g.part)):
            abort(409)

    @app.after_request
    def log(response):
        with transaction(path) as db:
            db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?)",
                       (g.utc, request.path, EXP, str(g.get("offset","")), response.status_code,
                        (perf_counter()-g.start)*1000, "batch" if response.status_code==200 else "error"))
        return response

    @app.post("/predict")
    def predictions():
        if encode(g.part)!=encode(rows[g.offset:g.offset+size]):
            abort(409)
        with transaction(path) as db:
            count = db.execute("SELECT count(*) FROM predictions").fetchone()[0]
            if count<g.offset:
                abort(409)
            if count==g.offset:
                groups = {"A":[], "B":[]}
                for i,r in enumerate(g.part, g.offset):
                    if set(r["features"])!=set(MODEL):
                        abort(400)
                    arm = assign(db, EXP, r["request_id"], 50, encode(PAIR))
                    groups[arm].append((i,r))
                for arm, group in groups.items():
                    prices = predict(arm, [r["features"] for _,r in group])
                    elapsed = (perf_counter()-g.start)*1000
                    for (i,r), price in zip(group, prices, strict=True):
                        if not math.isfinite(price) or price<=0:
                            abort(500)
                        rid = r["request_id"]
                        db.execute("INSERT INTO timing VALUES (?,?,?,?)",
                                   (rid,r["date"],stamp(i),PLAN))
                        db.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)",
                                   (EXP,rid,rid,encode(r["features"]),arm,PAIR[arm],
                                    float(price),g.utc,elapsed))
            return [dict(db.execute("SELECT request_id,arm,version,price_rub FROM predictions "
                        "WHERE request_id=?", (r["request_id"],)).fetchone()) for r in g.part]

    @app.post("/feedback")
    def feedback():
        with transaction(path) as db:
            if db.execute("SELECT count(*) FROM predictions").fetchone()[0]!=len(rows):
                abort(409)
            for r in g.part:
                rid, price = r["request_id"], r.get("actual_price")
                if (set(r)!={"request_id","actual_price"} or type(price) not in (int,float)
                        or not math.isfinite(price) or price<=0):
                    abort(400)
                old = db.execute("SELECT actual_price FROM feedback WHERE request_id=?", (rid,)).fetchone()
                if old and old[0]!=price:
                    abort(409)
                pred = db.execute("SELECT price_rub FROM predictions WHERE request_id=?", (rid,)).fetchone()[0]
                error = pred-price
                db.execute("INSERT OR IGNORE INTO feedback VALUES (?,?,?,?,?,?)",
                           (EXP,rid,price,error,int(abs(error)<=0.15*price),g.utc))
        return {"accepted":size}
    return app


def audit(path, rows, labels):
    with transaction(path) as db:
        for table in ("assignments","timing","predictions","feedback"):
            require(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]==len(rows), table)
        data = db.execute("""SELECT a.position,a.arm AS assigned,p.*,t.listing_date,
            t.simulated_at,t.plan_hash,f.actual_price,f.error_rub,f.simulated_hit,
            f.created_at AS feedback_at FROM predictions p JOIN assignments a USING(experiment_id,user_id)
            JOIN timing t USING(request_id) JOIN feedback f USING(experiment_id,request_id)
            ORDER BY a.position""").fetchall()
        events = [dict(x) for x in db.execute("SELECT * FROM events ORDER BY rowid")]
    counts = dict(A=0,B=0)
    for i,(r,y,d) in enumerate(zip(rows,labels,data,strict=True)):
        if i%20==0:
            block = list("A"*10+"B"*10)
            random.Random(f"42:{EXP}:{i//20}").shuffle(block)
        arm = block[i%20]
        price = y["actual_price"]
        err = d["price_rub"]-price
        require(d["position"]==i and d["experiment_id"]==EXP and d["plan_hash"]==PLAN
                and d["request_id"]==r["request_id"]==y["request_id"]==d["user_id"]
                and d["listing_date"]==r["date"] and d["simulated_at"]==stamp(i)
                and d["features"]==encode(r["features"]) and d["assigned"]==d["arm"]==arm
                and d["version"]==PAIR[arm] and 0<d["price_rub"]<math.inf
                and d["actual_price"]==price and d["error_rub"]==err
                and d["simulated_hit"]==int(abs(err)<=0.15*price)
                and d["feedback_at"]>=d["created_at"], f"invalid observation {i}")
        counts[arm]+=1
    return dict(counts=counts, observations=len(data), labels=len(labels), blocks=len(rows)//20,
                records_sha256=sha256(encode([dict(d) for d in data]).encode()).hexdigest(),
                events=events)


def registry(plan, load=True):
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    from src.registry_rules import TRACKING_URI, MODEL_NAME
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    versions = MlflowClient().search_model_versions(f"name='{MODEL_NAME}'")
    for arm,m in plan["models"].items():
        active = [v for v in versions if v.current_stage==m["stage"]]
        require(len(active)==1, "ambiguous stage")
        v = active[0]
        require(v.status=="READY" and str(v.version)==m["version"]==PAIR[arm]
                and v.run_id==m["run_id"] and v.tags.get("role")==arm
                and v.tags.get("source_sha256")==m["source_sha256"], "registry mismatch")
        print(arm, v.version, v.current_stage, v.run_id)
    if load:
        return {k:mlflow.sklearn.load_model(m["model_uri"]) for k,m in plan["models"].items()}


def cohort():
    path = DIR/"data_manifest.json"
    require(sha(path)==MANIFEST, "manifest changed")
    m = json.loads(path.read_text("utf8"))
    for name,digest in m["inputs"].items():
        require(sha(ROOT/name)==digest, name)
    reserve = DIR/"ab_test.parquet"
    require(sha(reserve)==m["files"]["ab_test"]["sha256"], "reserve changed")
    keys = pl.read_parquet(reserve, columns=["id","date"]).sort("id")
    require(keys.height==keys["id"].n_unique()==3200 and not keys["id"].null_count()
            and keys.filter(window("ab_test")).height==3200, "invalid reserve")
    order = list(range(3200))
    random.Random(42).shuffle(order)
    keys = keys[order]
    frame = keys.lazy().join(pl.scan_parquet(FEATURES).select("id",*MODEL),
            on="id",maintain_order="left").collect(engine="streaming")
    require(frame.select("id","date").equals(keys) and frame.filter(
            (pl.col("listing_year")==2025) & (pl.col("listing_month")==5)).height==3200,
            "feature mismatch")
    rows = [dict(request_id=str(r.pop("id")),date=r.pop("date").isoformat(),features=r)
            for r in frame.iter_rows(named=True)]
    return keys,rows,frame.select(*MODEL).schema


def targets(keys):
    prices = pl.scan_parquet(INPUT).filter(window("ab_test")).select("id","date","price")
    data = keys.lazy().join(prices,on=["id","date"],maintain_order="left").collect(engine="streaming")
    require(data.select("id","date").equals(keys) and data.filter(
            pl.col("price").is_finite() & (pl.col("price")>0)).height==3200, "label mismatch")
    return [dict(request_id=str(i),actual_price=float(p)) for i,_,p in data.iter_rows()]


def main():
    from werkzeug.serving import make_server
    from requests import Session
    from threadpoolctl import threadpool_limits
    from src.plan_ab import verify_plan
    from src.pycaret_compare import forecast
    from pycaret.regression import RegressionExperiment
    require(not REPORT.exists(), "Replay already closed. Preserve the existing report.")
    plan,digest = verify_plan()
    require(digest==PLAN,"wrong plan")
    models = registry(plan)
    keys,rows,schema = cohort()
    exp = RegressionExperiment()

    def predict(arm,xs):
        x = pl.DataFrame(xs,schema=schema).select(*MODEL).to_pandas()
        with threadpool_limits(limits=1):
            return forecast(exp,models[arm],x)

    token = secrets.token_hex()
    DB.parent.mkdir(parents=True,exist_ok=True)
    app = build_app(DB, rows, 400, predict, token)
    with make_server("127.0.0.1",0,app) as server, Session() as session:
        session.trust_env = False
        session.headers["Authorization"] = token
        thread = Thread(target=server.serve_forever,daemon=True)
        thread.start()

        def send(endpoint,items):
            for i in range(0,3200,400):
                batch = items[i:i+400]
                result = session.post(f"http://127.0.0.1:{server.server_port}/{endpoint}",
                        json=dict(experiment_id=EXP, rows=batch), timeout=120)
                result.raise_for_status()
                body = result.json()
                if endpoint=="predict":
                    require([r["request_id"] for r in body]==[r["request_id"] for r in batch]
                            and all(r["version"]==PAIR[r["arm"]] and r["price_rub"]>0 for r in body),
                            "invalid response")
                else:
                    require(body=={"accepted":400}, "feedback failed")
                print(endpoint,i+400)
        try:
            send("predict",rows)
            labels = targets(keys)
            send("feedback",labels)
        finally:
            server.shutdown()
            thread.join()
    report = audit(DB,rows,labels)
    require(report["counts"]=={"A":1600,"B":1600}, "unbalanced")
    for endpoint in ("/predict","/feedback"):
        require({e["request_id"] for e in report["events"] if e["endpoint"]==endpoint
                and e["status"]==200}=={str(i) for i in range(0,3200,400)}, "HTTP log incomplete")
    registry(plan,False)
    report.update(experiment_id=EXP,plan_sha256=PLAN,manifest_sha256=MANIFEST,
                  models=plan["models"],traffic=plan["traffic"],closed_at=now(),
                  status="COLLECTED",reaction="simulated_hit", price_source="historical_listing")
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    with REPORT.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2)
    print(REPORT,report["counts"],report["records_sha256"])


if __name__=="__main__":
    import logging
    try:
        main()
    except Exception:
        logging.basicConfig(filename=ROOT/"logs/ab_replay.log",level=logging.ERROR,force=True)
        logging.exception("Replay stopped")
        raise
