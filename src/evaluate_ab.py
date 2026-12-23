"""Read-only Airflow checks for the already evaluated car-ab-v1."""
from contextlib import closing
from hashlib import sha256
import json
import math
import sqlite3
import numpy as np
from src import ab_final as final, ab_replay as replay, release_ab as release
from src.splits import require, sha, ROOT

RECEIPT = "74d050875baed48f91e79c1fd27dab249c177dbfd4b56972a02ed227248bf303"


def sealed(path,digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest()==digest,"changed file: "+path.name)
    return json.loads(data)


def progress(path,per_arm):
    counts = {"A":0,"B":0}
    if not path.exists():
        return dict(ready=False,labels=0,counts=counts)
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        require(not db.execute("PRAGMA foreign_key_check").fetchall(),"broken foreign keys")
        rows = db.execute("""SELECT p.experiment_id,p.request_id,p.user_id,p.arm,p.version,
            p.price_rub,a.arm,f.request_id,f.actual_price,f.simulated_hit
            FROM predictions p LEFT JOIN assignments a USING(experiment_id,user_id)
            LEFT JOIN feedback f USING(experiment_id,request_id)""")
        labels = 0
        seen = set()
        for exp,rid,uid,arm,v,x,assigned,linked,y,hit in rows:
            require(exp==replay.EXP and uid==rid and rid not in seen and arm in counts
                    and arm==assigned and v==replay.PAIR[arm] and x is not None and 0<x<math.inf,
                    "invalid assignment")
            seen.add(rid)
            counts[arm]+=1
            if linked is not None:
                require(y is not None and 0<y<math.inf and hit in (0,1),"invalid label")
                labels+=1
        require(max(counts.values())<=per_arm and
                db.execute("SELECT count(*) FROM feedback").fetchone()[0]==labels,"extra rows")
    return dict(ready=labels==2*per_arm,labels=labels,counts=counts)


def ready():
    data = progress(replay.DB,1600)
    if replay.REPORT.exists():
        sealed(replay.REPORT,final.CLOSURE)
        require(data["ready"],"closed experiment missing labels")
    else:
        require(not final.RESULT.exists(),"missing closure")
        data["ready"]=False
    return data


def inputs():
    plan = sealed(ROOT/"config/ab_plan.json",replay.PLAN)
    closed = sealed(replay.REPORT,final.CLOSURE)
    result = sealed(final.RESULT,release.DIGEST)
    require(plan["experiment_id"]==closed["experiment_id"]==result["experiment_id"]==replay.EXP
            and plan["models"]==closed["models"]==result["models"]
            and closed["plan_sha256"]==replay.PLAN==result["plan_sha256"]
            and result["closure_sha256"]==final.CLOSURE
            and result["records_sha256"]==closed["records_sha256"]
            and closed["status"]=="COLLECTED","mixed experiment")
    return closed,result


def audit():
    require(ready()["ready"],"experiment pending")
    closed,result = inputs()
    before = sha(replay.DB)
    keys,rows,_ = replay.cohort()
    labels = replay.targets(keys)
    arms,pred = final.snapshot(replay,rows,labels,closed)
    actual = np.array([v["actual_price"] for v in labels])
    for k in "AB":
        mask = arms==k
        require(mask.sum()==1600 and final.metrics(actual[mask],pred[mask])==result["groups"][k],
                "metric mismatch")
    require(before==sha(replay.DB),"database changed")
    return dict(experiment=replay.EXP,blocks=closed["blocks"],counts=closed["counts"],
                verified_labels=len(actual),db_sha256=before,records_sha256=result["records_sha256"])


def summary(result):
    groups,t = result["groups"],result["test"]
    promote = release.decision(groups,t)
    return dict(decision="PROMOTE_B" if promote else "KEEP_A",p=t["p"],
                rate_A=groups["A"]["rate"],rate_B=groups["B"]["rate"],
                delta_pp=t["delta"]*100,ci95_pp=[100*t["low"],100*t["high"]],
                source="sealed_final_analysis")


def evaluate():
    return summary(inputs()[1])


def registry():
    from mlflow.tracking import MlflowClient
    _,result = inputs()
    decision = summary(result)["decision"]
    client = MlflowClient(tracking_uri=release.TRACKING_URI,registry_uri=release.TRACKING_URI)
    stages = release.state(client,result["models"])
    if decision=="PROMOTE_B":
        receipt = sealed(release.OUT/"release.json",RECEIPT)
        intent = receipt["intent"]
        require(intent==json.loads((release.OUT/"intent.json").read_text("utf8"))
                and intent["versions"]==result["models"] and intent["result_sha256"]==release.DIGEST
                and intent["decision"]==decision and stages==receipt["after"]==release.AFTER
                and receipt["production_check"]["ok"],"release mismatch")
    else:
        require(stages==release.BEFORE,"unexpected promotion")
    return dict(decision=decision,stages=stages,versions=replay.PAIR,
                db_sha256=sha(replay.DB),registry_changed=False)

