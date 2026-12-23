import pytest
pytest.importorskip("mlflow")
from src.monitor_train import gate, DatesCV, check_extra, WINDOW
from types import SimpleNamespace
import numpy as np


def test_schedule():
    d = np.repeat(np.arange(1,26),3)
    folds = list(DatesCV(d).split(d))
    assert len(folds)==2
    for a,b in folds:
        assert max(d[a])<min(d[b])


@pytest.mark.parametrize("candidate,expected",[(99,True),(100,False),(101,False)])
def test_quality(candidate,expected):
    def metrics(v):
        return dict(MAE=v,Count=100881,NonPositiveCount=0,HitRate_15=50)
    assert gate(metrics(candidate),metrics(100))==expected
    with pytest.raises(ValueError):
        gate(dict(metrics(candidate),Count=0),metrics(100))


def test_conflict():
    v=SimpleNamespace(current_stage="Staging",tags={"window":WINDOW,"role":"candidate"},
                      status="READY",version="3",run_id="r")
    check_extra(v)
    for field,value in [("status","FAILED"),("tags",{}),("current_stage","Production")]:
        with pytest.raises(ValueError):
            check_extra(SimpleNamespace(**{**vars(v),field:value}))

def test_reuse_and_reject_changes(tmp_path,monkeypatch):
    from src import monitor_train as module
    monkeypatch.setattr(module,"FIT",tmp_path/"comparison.json")
    monkeypatch.setattr(module,"MODEL_FILE",tmp_path/"model.pkl")
    monkeypatch.setattr(module,"preflight",lambda: {})
    module.MODEL_FILE.write_bytes(b"model")
    metrics=dict(MAE=50,Count=100881,NonPositiveCount=0,HitRate_15=60)
    record=dict(window=WINDOW,sha256=module.sha(module.MODEL_FILE),winner="MLP_F",
                metrics={"MLP_F":metrics},production_metrics=dict(metrics,MAE=70),
                quality_pass=True,cv_mae={"MLP_F":55})
    module.save(module.FIT,record)
    assert module.fit_job()["cached"] is True
    assert module.quality()["approved"] is True
    module.save(module.FIT,dict(record,quality_pass=False))
    with pytest.raises(ValueError):
        module.quality()
    module.save(module.FIT,record)
    module.MODEL_FILE.write_bytes(b"changed")
    with pytest.raises(ValueError):
        module.fit_job()


def test_invalid_calendar():
    for bad in (np.arange(1,25),np.arange(25,0,-1)):
        with pytest.raises(ValueError):
            DatesCV(bad)


def test_failed_gate_keeps_production(monkeypatch):
    from src import monitor_train as module
    monkeypatch.setattr(module,"preflight",lambda: {})
    monkeypatch.setattr(module,"checked",lambda: {"quality_pass":False})
    with pytest.raises(ValueError,match="quality gate declined"):
        module.stage()

def test_success_temporary_registry(tmp_path,monkeypatch):
    """Synthetic integration only. No access to the live registry or production dataset."""
    import joblib
    import pandas as pd
    import mlflow.sklearn
    from sklearn.dummy import DummyRegressor
    from pycaret.regression import RegressionExperiment
    from src import monitor_train as m, pycaret_compare
    from src.train_mlp import score

    monkeypatch.chdir(tmp_path)
    uri = "sqlite:///"+(tmp_path/"test.db").as_posix()
    old = mlflow.get_tracking_uri(),mlflow.get_registry_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    try:
        c = mlflow.MlflowClient()
        name = "car-controlled-demo"
        monkeypatch.setattr(m,"MODEL_NAME",name)
        monkeypatch.setattr(m,"EXPERIMENT_NAME",name)
        monkeypatch.setattr(m,"OUT",tmp_path)
        monkeypatch.setattr(m,"FIT",tmp_path/"comparison.json")
        monkeypatch.setattr(m,"STAGED",tmp_path/"staging.json")
        monkeypatch.setattr(m,"MODEL_FILE",tmp_path/"winner.pkl")
        monkeypatch.setattr(m,"preflight",lambda:None)
        monkeypatch.setattr(RegressionExperiment,"load_model",lambda self,path,verbose: joblib.load(path+".pkl"))
        monkeypatch.setattr(pycaret_compare,"forecast",lambda exp,model,x:model.predict(x))
        x = pd.DataFrame({"km":np.arange(100881,dtype=float)})
        y = 1000.+x.km.to_numpy()%100
        monkeypatch.setattr(m,"dataset",lambda:(None,None,x,y))
        exp_id = c.create_experiment(name,artifact_location=(tmp_path/"store").as_uri())
        c.create_registered_model(name)
        for value,phase in [(500,"Archived"),(750,"Production")]:
            model = DummyRegressor(strategy="constant",constant=value).fit(x,y)
            with mlflow.start_run(experiment_id=exp_id) as run:
                mlflow.sklearn.log_model(model,"model",pip_requirements=["scikit-learn"])
                v=mlflow.register_model("runs:/"+run.info.run_id+"/model",name)
                c.transition_model_version_stage(name,v.version,phase)
        base = score(y,model.predict(x))
        candidate = DummyRegressor().fit(x,y)
        joblib.dump(candidate,m.MODEL_FILE)
        (tmp_path/"cv.csv").write_text("demo")
        m.save(m.FIT,dict(window=m.WINDOW,train_rows=len(y),manifest="demo",
                        sha256=m.sha(m.MODEL_FILE),winner="dummy",quality_pass=True,
                        metrics={"dummy":score(y,candidate.predict(x))},production_metrics=base))
        result=m.stage()
        assert result["stage"]=="Staging" and result["max_diff"]==0
        assert m.stage()["cached"]
        assert len(c.search_model_versions())==3
        assert c.get_model_version(name,"2").current_stage=="Production"
    finally:
        mlflow.set_tracking_uri(old[0])
        mlflow.set_registry_uri(old[1])
