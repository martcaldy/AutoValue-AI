import json
import pytest
mlflow = pytest.importorskip("mlflow")
from mlflow.tracking import MlflowClient
from src.release_ab import release, decision, state, BEFORE, AFTER, NAME


@pytest.fixture
def pair(tmp_path):
    uri = "sqlite:///" + (tmp_path / "registry.db").as_posix()
    c = MlflowClient(tracking_uri=uri, registry_uri=uri)
    c.create_registered_model(NAME)
    models = {}
    for arm,stage in BEFORE.items():
        run = c.create_run("0")
        rid = run.info.run_id
        v = c.create_model_version(NAME, tmp_path.as_uri(), rid, tags={"role":arm,"source_sha256":arm})
        c.transition_model_version_stage(NAME, v.version, stage)
        models[arm] = dict(version=str(v.version),run_id=rid,source_sha256=arm)
    return c,models,tmp_path/"release"


def test_transition_recovery(pair):
    c,m,path = pair
    assert state(c,m)==BEFORE
    def failed():
        raise ConnectionError("after transition")
    with pytest.raises(ConnectionError):
        release(c,m,path,lambda:None,failed)
    assert state(c,m)==AFTER
    assert not (path/"release.json").exists()
    result = release(c,m,path,None,lambda:{"ok":True})
    assert result["after"]==AFTER
    assert release(c,m,path,None,None)==result
    assert json.loads((path/"release.json").read_text("utf8"))==result


def test_conflicts(pair):
    c,m,path = pair
    with pytest.raises(ValueError):
        release(c,m,path,lambda: (_ for _ in ()).throw(ValueError("bad data")),None)
    assert state(c,m)==BEFORE
    c.set_model_version_tag(NAME,"1","source_sha256","changed")
    with pytest.raises(ValueError):
        release(c,m,path,None,None)


def test_unexpected_version(pair):
    c,m,path = pair
    c.create_model_version(NAME,path.as_uri(),m["B"]["run_id"])
    with pytest.raises(ValueError):
        state(c,m)


@pytest.mark.parametrize("p,b,expected",[(.01,.6,True),(.05,.6,False),(.001,.2,False)])
def test_gate(p,b,expected):
    groups = {k:dict(n=1600,hits=int(v*1600),rate=v) for k,v in zip("AB",(.5,b))}
    t = dict(p=p,delta=b-.5,decision="PROMOTE_B" if expected else "KEEP_A")
    assert decision(groups,t)==expected
    groups["B"]["n"]=1599
    with pytest.raises(ValueError):
        decision(groups,t)
