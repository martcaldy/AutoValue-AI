"""Fixed January refresh, separate from the sealed car-ab-v1 test."""
from importlib.metadata import version
import json
import os
import sys
import subprocess
import numpy as np
from sklearn.model_selection import BaseCrossValidator
from src.splits import ROOT, MODEL, sha, require
from src.registry_rules import TRACKING_URI, MODEL_NAME, EXPERIMENT_NAME

WINDOW = "jan25-v1"
OUT = ROOT/"docs/reports/monitor"/WINDOW
FIT = OUT/"comparison.json"
MODEL_FILE = ROOT/"models/monitor"/WINDOW/"winner.pkl"
STAGED = OUT/"staging.json"


class DatesCV(BaseCrossValidator):
    def __init__(self, days):
        self.days = np.asarray(days)
        require(set(self.days)==set(range(1,26)) and np.all(np.diff(self.days.astype(int))>=0),
                "unordered dates")

    def get_n_splits(self,X=None,y=None,groups=None):
        return 2

    def split(self,X,y=None,groups=None):
        require(len(X)==len(self.days),"CV length")
        for end in (11,18):
            yield np.flatnonzero(self.days<=end),np.flatnonzero(
                (self.days>end)&(self.days<=end+7))


def gate(new,old):
    for m in (new,old):
        require(m["Count"]==100881 and m["NonPositiveCount"]==0
                and 0<=m["MAE"]<float("inf") and 0<=m["HitRate_15"]<=100,"invalid evaluation")
    return bool(new["MAE"]<old["MAE"])


def check_extra(v):
    require(v.status=="READY" and v.current_stage in ("None","Staging") and
            v.tags.get("window")==WINDOW and v.tags.get("role")=="candidate",
            "another candidate exists")


def read(path):
    return json.loads(path.read_text("utf8"))


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),"utf8")
    os.replace(temp,path)


def preflight():
    import mlflow
    from src.ml_worker import registry_check
    from src.retraining import verify_inputs
    from src.ab_replay import MANIFEST
    baseline = registry_check()
    verify_inputs()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    client = mlflow.MlflowClient()
    extra = [v for v in client.search_model_versions(f"name='{MODEL_NAME}'")
             if str(v.version) not in ("1","2")]
    require(len(extra)<=1,"multiple candidates")
    if extra:
        check_extra(extra[0])
        require(FIT.exists() and extra[0].tags.get("source_sha256")==read(FIT)["sha256"],
                "candidate mismatch")
    if STAGED.exists():
        require(extra and extra[0].current_stage=="Staging" and
                extra[0].run_id==read(STAGED)["run_id"],"staging changed")
    return dict(window=WINDOW,manifest=MANIFEST,production=baseline["production"],
                already_staged=STAGED.exists())


def dataset():
    import pandas as pd
    from src.persistence import validation
    keys,x,y = validation()
    dates = pd.to_datetime(keys["date"].to_numpy())
    order = np.argsort(dates.to_numpy(),kind="stable")
    dates = dates[order]
    require(keys["id"].n_unique()==207195 and set(dates.year)=={2025} and
            sum(dates.month==1)==106314 and sum(dates.month==2)==100881,"window mismatch")
    frame = x.to_pandas().iloc[order].reset_index(drop=True)
    require(list(frame.columns)==list(MODEL),"schema")
    frame["price"] = np.asarray(y).reshape(-1)[order]
    require(np.isfinite(frame.price).all() and (frame.price>0).all(),"labels")
    jan = frame.iloc[:106314].copy()
    feb = frame.iloc[106314:].reset_index(drop=True)
    return jan,dates.day[:106314].to_numpy(),feb.drop(columns="price"),feb.price.to_numpy()


def train():
    import mlflow.sklearn
    from pycaret.regression import RegressionExperiment
    from src.pycaret_candidates import candidates
    from src.pycaret_compare import eligible,forecast,select_best
    from src.train_mlp import score
    meta = preflight()
    require(not FIT.exists() and not meta["already_staged"],"window already fitted")
    from src.ml_worker import drift_check
    require(not drift_check(False)["drift"] and drift_check(True)["drift"],"missing signal")
    jan,days,x,y = dataset()
    cv = DatesCV(days[days<=25])
    exp = RegressionExperiment()
    exp.setup(data=jan.loc[days<=25].copy(),test_data=jan.loc[days>25].copy(),
              target="price",preprocess=False,fold_strategy=cv,data_split_shuffle=False,
              fold_shuffle=False,session_id=42,n_jobs=1,html=False,verbose=False,
              system_log=False,memory=False)
    require(exp.get_config("X_train").index.equals(jan.index[days<=25]),"train order")
    pool = candidates()
    names = [type(m).__name__ for m in pool]
    print("PyCaret compare_models",names,flush=True)
    ranked = exp.compare_models(include=pool,fold=cv,n_select=3,sort="MAE",
                                errors="raise",verbose=False,round=6)
    table = exp.pull().copy()
    table["Candidate"] = [names[int(i)] for i in table.index]
    require(len(table)==3 and set(table.Candidate)==set(names)
            and list(table.Candidate)==[type(m).__name__ for m in ranked]
            and np.isfinite(table.MAE).all(),"incomplete comparison")
    print(table.to_string(),flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    table.to_csv(OUT/"cv.csv",index=False)
    scores,models,examples = {},{},{}
    for m in ranked:
        name = type(m).__name__
        print("finalize_model",name,flush=True)
        model = exp.finalize_model(m,model_only=True)
        scaler = model.regressor_["preprocessing"]["columns"].named_transformers_["numeric"]["scaler"]
        require(np.all(scaler.n_samples_seen_==len(jan)),"wrong fit size")
        pred = forecast(exp,model,x)
        if eligible(pred,len(y)):
            scores[name] = score(y,pred)
            examples[name] = float(pred[0])
            models[name] = model
            print(name,scores[name],flush=True)
    winner = select_best(scores)
    prod = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/2")
    baseline = score(y,forecast(exp,prod,x))
    approved = gate(scores[winner],baseline)
    MODEL_FILE.parent.mkdir(parents=True,exist_ok=True)
    exp.save_model(models[winner],str(MODEL_FILE.with_suffix("")),verbose=False)
    save(FIT,dict(**meta,train_rows=len(jan),validation_rows=len(y),winner=winner,
                  metrics=scores,production_metrics=baseline,quality_pass=approved,
                  seed=42,sha256=sha(MODEL_FILE),first_prediction=examples,
                  simulated_trigger=True,training_data="2025-01",validation_data="2025-02",
                  cv_mae=dict(zip(table.Candidate,table.MAE.astype(float)))))


def checked():
    fit = read(FIT)
    require(fit["window"]==WINDOW and sha(MODEL_FILE)==fit["sha256"],"model changed")
    from src.pycaret_compare import select_best
    require(select_best(fit["metrics"])==fit["winner"] and
            gate(fit["metrics"][fit["winner"]],fit["production_metrics"])==fit["quality_pass"],
            "quality decision mismatch")
    return fit


def fit_job():
    preflight()
    cached = FIT.exists()
    if not cached:
        with (ROOT/"logs/monitor_train.log").open("a",encoding="utf8") as log:
            subprocess.run([sys.executable,"-X","utf8","-u","-m","src.monitor_train"],
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
    fit = checked()
    return dict(cached=cached,cv_mae=fit["cv_mae"],winner=fit["winner"],
                validation_mae={k:m["MAE"] for k,m in fit["metrics"].items()})


def quality():
    f = checked()
    return dict(approved=f["quality_pass"],winner=f["winner"],
                mae=f["metrics"][f["winner"]]["MAE"],production_mae=f["production_metrics"]["MAE"])



def stage():
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from pycaret.regression import RegressionExperiment
    from src.pycaret_compare import forecast,eligible
    from src.train_mlp import score
    from threadpoolctl import threadpool_limits
    preflight()
    f = checked()
    require(f["quality_pass"],"quality gate declined")
    if STAGED.exists():
        return dict(read(STAGED),cached=True)
    client = mlflow.MlflowClient()
    tags = dict(window=WINDOW,role="candidate",source_sha256=f["sha256"],
                trigger="simulated_km",project="AutoValue AI")
    with threadpool_limits(limits=1):
        _,_,x,y = dataset()
        exp = RegressionExperiment()
        model = exp.load_model(str(MODEL_FILE.with_suffix("")),verbose=False)
        pred = forecast(exp,model,x)
        require(eligible(pred,len(y)),"invalid forecasts")
        scores = score(y,pred)
        prod = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/2")
        baseline = score(y,forecast(exp,prod,x))
        require(gate(scores,baseline) and abs(scores["MAE"]-f["metrics"][f["winner"]]["MAE"])<.01,
                "quality not reproduced")
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        extra = [v for v in versions if v.tags.get("window")==WINDOW]
        if extra:
            v = extra[0]
            check_extra(v)
        else:
            mlflow.set_experiment(EXPERIMENT_NAME)
            with mlflow.start_run(run_name="Airflow-"+WINDOW,tags=tags) as run:
                mlflow.log_params(dict(winner=f["winner"],seed=42,train="2025-01",validation="2025-02",
                                       manifest=f["manifest"],train_rows=f["train_rows"],baseline="v2"))
                mlflow.log_metrics({k:scores[k] for k in ("MAE","RMSE","R2","MedAPE","HitRate_15")})
                mlflow.log_metric("production_MAE",baseline["MAE"])
                mlflow.log_artifact(str(FIT))
                mlflow.log_artifact(str(OUT/"cv.csv"))
                packages = "mlflow pycaret numpy pandas scikit-learn scipy polars pyarrow lightgbm joblib".split()
                mlflow.sklearn.log_model(model,"model",signature=infer_signature(x.iloc[:1000],pred[:1000]),
                    pip_requirements=[f"{p}=={version(p)}" for p in packages],code_paths=[str(ROOT/"src")])
                uri = f"runs:/{run.info.run_id}/model"
            preflight()
            require(len(client.search_model_versions(f"name='{MODEL_NAME}'"))==2,"registry changed")
            v = mlflow.register_model(uri,MODEL_NAME,tags=tags)
        v = client.get_model_version(MODEL_NAME,v.version)
        check_extra(v)
        require(v.tags["source_sha256"]==f["sha256"],"wrong candidate")
        restored = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{v.version}")
        again = forecast(exp,restored,x)
        err = float(np.max(np.abs(again-pred)))
        require(eligible(again,len(y)) and err<=.01,"registry prediction mismatch")
        preflight()
        if v.current_stage=="None":
            client.transition_model_version_stage(MODEL_NAME,v.version,"Staging",archive_existing_versions=False)
        result = client.get_model_version(MODEL_NAME,v.version)
        require(result.current_stage=="Staging" and
                client.get_model_version(MODEL_NAME,"2").current_stage=="Production","stage mismatch")
        report = dict(window=WINDOW,version=str(v.version),run_id=v.run_id,winner=f["winner"],
                      stage="Staging",production="2",max_diff=err,validated=len(y),sha256=f["sha256"])
        save(STAGED,report)
        return report

if __name__=="__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        train()
