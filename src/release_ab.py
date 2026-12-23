"""Release the sealed car-ab-v1 decision. No training or new hypothesis test."""
import argparse
import json
import logging
import math
from hashlib import sha256

import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src import ab_final as final, ab_replay as replay
from src.car_api import now, transaction
from src.features import manual, model_matrix
from src.registry_rules import MODEL_NAME as NAME, TRACKING_URI
from src.splits import ROOT, require, sha

DIGEST = "34fe1907a547e4b2c480662b186789558364097af8838f932f4c319a410d954a"
BEFORE = dict(A="Production",B="Staging")
AFTER = dict(A="Archived",B="Production")
OUT = ROOT/"docs/reports/ab_release"


def decision(groups,test):
    for k in "AB":
        g = groups[k]
        require(g["n"]==1600 and 0<=g["hits"]<=1600 and g["hits"]/1600==g["rate"],
                "incomplete group")
    delta = groups["B"]["rate"]-groups["A"]["rate"]
    require(0<=test["p"]<=1 and delta==test["delta"],"invalid test")
    approve = delta>0 and test["p"]<.05
    require(test["decision"]==("PROMOTE_B" if approve else "KEEP_A"),"decision mismatch")
    return approve


def state(client,models):
    items = client.search_model_versions(f"name='{NAME}'")
    lookup = {str(v.version):v for v in items}
    # Only a completed release can coexist with the verified next training window.
    extras = set(lookup)-set(replay.PAIR.values())
    if extras:
        from src.monitor_train import check_extra, WINDOW
        require(len(extras)==1 and lookup.get("1") and lookup.get("2")
                and lookup["1"].current_stage=="Archived" and lookup["2"].current_stage=="Production"
                and (OUT/"release.json").exists(),"unexpected registry versions")
        extra = lookup[extras.pop()]
        check_extra(extra)
        path = ROOT/"docs/reports/monitor"/WINDOW/"comparison.json"
        require(path.exists() and extra.tags.get("source_sha256")==json.loads(
            path.read_text("utf8"))["sha256"],"unverified next window")
    require(set(replay.PAIR.values())<=set(lookup),"incomplete registry")
    stages = {}
    for arm,m in models.items():
        v = lookup[m["version"]]
        require(v.name==NAME and v.status=="READY" and v.run_id==m["run_id"]
                and v.tags.get("role")==arm and v.tags.get("source_sha256")==m["source_sha256"],
                "version identity mismatch")
        stages[arm] = v.current_stage
    require(stages in (BEFORE,AFTER),"unexpected stages")
    return stages


def release(client,models,path,preflight,smoke):
    intent = path/"intent.json"
    receipt = path/"release.json"
    identity = dict(experiment_id=replay.EXP,model=NAME,versions=models,
                    result_sha256=DIGEST,before=BEFORE,decision="PROMOTE_B")
    current = state(client,models)
    if intent.exists():
        saved = json.loads(intent.read_text("utf8"))
        require(all(saved[k]==v for k,v in identity.items()),"conflicting release intent")
    else:
        require(current==BEFORE and not receipt.exists(),"untracked release")
    if receipt.exists():
        report = json.loads(receipt.read_text("utf8"))
        require(current==report["after"]==AFTER and report["intent"]==saved
                and report["production_check"]["ok"] is True,"release receipt mismatch")
        return report
    if current==BEFORE:
        preflight()
        require(state(client,models)==BEFORE,"registry moved during validation")
        if not intent.exists():
            saved = dict(identity,verified_at=now())
            final.save_once(intent,saved)
        client.transition_model_version_stage(name=NAME,version=models["B"]["version"],
                                              stage="Production",archive_existing_versions=True)
    require(state(client,models)==AFTER,"transition not confirmed")
    checked = smoke()
    require(checked["ok"] and state(client,models)==AFTER,"production check failed")
    report = dict(intent=saved,after=AFTER,production_check=checked,confirmed_at=now())
    final.save_once(receipt,report)
    return report


def production_check():
    from pycaret.regression import RegressionExperiment
    from src.pycaret_compare import forecast
    uri = f"models:/{NAME}/Production"
    car = dict(brand="toyota",model="Camry",made=2018,km=90000,
               region="Свердловская область",date="2025-05-01",power=181,liters=2.5,
               transmission="automatic",body="sedan",engine="petrol",drive="front",steering="left")
    frame = model_matrix(manual(car)).to_pandas()
    def predict(source):
        return float(forecast(RegressionExperiment(),mlflow.sklearn.load_model(source),frame)[0])
    x = predict(uri)
    y = predict(f"models:/{NAME}/2")
    require(0<x<math.inf and abs(x-y)<=.01,"Production and v2 disagree")
    return dict(ok=True,uri=uri,version="2",synthetic_car=car,price_rub=x,v2_price_rub=y)


def main(apply):
    if not final.RESULT.exists():
        print("WAIT: missing final result")
        return
    raw = final.RESULT.read_bytes()
    require(sha256(raw).hexdigest()==DIGEST,"sealed result changed")
    result = json.loads(raw)
    require(sha(ROOT/"config/ab_plan.json")==result["plan_sha256"]==replay.PLAN
            and sha(replay.REPORT)==result["closure_sha256"]==final.CLOSURE,
            "sealed inputs changed")
    if not decision(result["groups"],result["test"]):
        print("KEEP_A")
        return
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    client = MlflowClient()
    models = result["models"]
    def verify():
        plan,closed,arms,x,y,_,_ = final.check()
        require(models==plan["models"] and result["records_sha256"]==closed["records_sha256"]
                and sha(final.RESULT)==DIGEST,"source mismatch")
        for arm in "AB":
            group = final.metrics(y[arms==arm],x[arms==arm])
            require(group==result["groups"][arm],"metric mismatch")

    print(NAME, state(client,models),result["test"]["decision"])
    if not apply:
        if state(client,models)==BEFORE:
            verify()
        print("Read-only registry check complete")
        return
    with transaction(ROOT/"artifacts/router/release_lock.sqlite"):
        report = release(client,models,OUT,verify,production_check)
    print(report["confirmed_at"],report["after"],report["production_check"]["price_rub"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply",action="store_true")
    try:
        main(parser.parse_args().apply)
    except Exception:
        logging.basicConfig(filename=ROOT/"logs/release_ab.log",level=logging.ERROR,force=True)
        logging.exception("Release interrupted. Check registry and intent before retry.")
        raise

