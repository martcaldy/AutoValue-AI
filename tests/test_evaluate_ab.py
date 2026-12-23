import sqlite3
import pytest
pytest.importorskip("mlflow")
from src import evaluate_ab as ab
from src.car_api import SCHEMA


def fixture_db(path):
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO series VALUES (?,?,?)",(ab.replay.EXP,50,"pair"))
        for i in range(4):
            arm = "AB"[i%2]
            db.execute("INSERT INTO assignments VALUES (?,?,?,?)",(ab.replay.EXP,str(i),i,arm))
            db.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)",
                (ab.replay.EXP,str(i),str(i),"{}",arm,ab.replay.PAIR[arm],100,"utc",1))
            db.execute("INSERT INTO feedback VALUES (?,?,?,?,?,?)",
                (ab.replay.EXP,str(i),100,0,1,"utc"))
    return path


def test_wait_and_complete(tmp_path):
    path = tmp_path/"test.db"
    assert not ab.progress(path,2)["ready"] and not path.exists()
    fixture_db(path)
    assert ab.progress(path,2)["ready"]
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM feedback WHERE request_id='0'")
    assert not ab.progress(path,2)["ready"]
    assert ab.progress(path,2)["labels"]==3


@pytest.mark.parametrize("sql",[
    "UPDATE predictions SET arm='A'",
    "UPDATE predictions SET version='99'",
    "UPDATE feedback SET actual_price=0",
    "UPDATE predictions SET experiment_id='demo'",
    "UPDATE feedback SET simulated_hit=NULL",
    "UPDATE predictions SET user_id='0'"])
def test_corruption(tmp_path,sql):
    path = fixture_db(tmp_path/"test.db")
    with sqlite3.connect(path) as db:
        db.execute(sql)
    with pytest.raises(ValueError):
        ab.progress(path,2)


def test_wrong_hash(tmp_path):
    path = tmp_path/"seal.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        ab.sealed(path,"0"*64)


def test_release_rule():
    groups = {k:dict(n=1600,hits=n,rate=n/1600) for k,n in zip("AB",(400,800))}
    result = dict(groups=groups,test=dict(p=.05,decision="KEEP_A",delta=.25,low=.1,high=.4))
    assert ab.summary(result)["decision"]=="KEEP_A"
    result["test"]["decision"]="PROMOTE_B"
    with pytest.raises(ValueError):
        ab.summary(result)
    result["test"]["p"]=.01
    assert ab.summary(result)["decision"]=="PROMOTE_B"
