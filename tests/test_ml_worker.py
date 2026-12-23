import pytest
pytest.importorskip("flask")
from src.ml_worker import create_app

TOKEN = "a"*64
HEAD = {"Authorization":"Bearer "+TOKEN}


def test_routes(caplog):
    calls = []
    app = create_app(TOKEN, {"registry": lambda: calls.append(1) or {"version":"2"}})
    client = app.test_client()
    assert client.get("/health").status_code==200
    assert client.post("/jobs/registry").status_code==401
    assert client.post("/jobs/registry",headers={"Authorization":"Bearer bad"}).status_code==401
    assert client.post("/jobs/registry",headers=HEAD,json={"cmd":"anything"}).status_code==400
    assert client.post("/jobs/registry?path=x",headers=HEAD).status_code==400
    assert client.post("/jobs/release",headers=HEAD).status_code==404
    assert client.get("/jobs/registry",headers=HEAD).status_code==405
    assert not calls
    assert client.post("/jobs/registry",headers=HEAD).json["result"]=={"version":"2"}
    assert calls==[1]
    assert TOKEN not in caplog.text


def test_errors():
    def broken():
        raise RuntimeError("internal details")
    c = create_app(TOKEN,{"registry":broken}).test_client()
    for _ in range(2):
        r = c.post("/jobs/registry",headers=HEAD)
        assert r.status_code==503 and b"internal details" not in r.data
    with pytest.raises(ValueError):
        create_app("",{})


def test_busy():
    def busy():
        assert app.test_client().post("/jobs/busy",headers=HEAD).status_code==409
        return {}
    app = create_app(TOKEN,{"busy":busy})
    assert app.test_client().post("/jobs/busy",headers=HEAD).status_code==200


def test_drift(monkeypatch):
    import polars as pl
    from src import ml_worker as w
    def sample(role):
        offset = 0 if role=="reference" else 100
        return pl.DataFrame({"id":range(offset,offset+100)}),pl.DataFrame(
            {"km":range(100),"vehicle_age":[4]*100})
    monkeypatch.setattr(w,"load_features",sample)
    monkeypatch.setattr(w,"check_manifest",lambda:None)
    assert w.drift_check(False)["drift"] is False
    assert w.drift_check(True)["drift"] is True
