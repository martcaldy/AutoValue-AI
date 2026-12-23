from concurrent.futures import ThreadPoolExecutor
import sqlite3
import pytest

pytest.importorskip("flask")
from src.car_api import create_app


def app_at(path, predict=lambda g, x: 85000):
    return create_app(path, {"A": "1", "B": "2"}, predict)


def payload(i=1):
    return dict(experiment_id="demo-test", request_id=f"r{i}", user_id=f"u{i}",
                car=dict(brand="toyota", model="Camry", region="Екатеринбург",
                         date="2025-01-01", made=2018, km=90000))


@pytest.mark.parametrize("share,n", [(50, 10), (70, 14)])
def test_parallel_blocks(tmp_path, share, n):
    app = app_at(tmp_path / "test.db")
    def submit(i):
        with app.test_client() as c:
            return c.post("/predict", json=dict(payload(i), share_a=share)).json
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(submit, range(40)))
    assert sum(row["group"] == "A" for row in rows) == 2*n
    assert all(row["version"] == {"A":"1","B":"2"}[row["group"]] for row in rows)


def test_replay_restart_and_feedback(tmp_path):
    db = tmp_path / "test.db"
    def infer(g, x):
        assert x.shape == (1, 18) and "price" not in x
        return 85000
    c = app_at(db, infer).test_client()
    first = c.post("/predict", json=payload()).json
    c = app_at(db).test_client()
    assert c.post("/predict", json=payload()).json == first
    assert c.post("/predict", json=dict(payload(), user_id="u2")).status_code == 409
    assert c.post("/predict", json=dict(payload(2), user_id="u1")).json["group"] == first["group"]
    assert c.post("/predict", json=dict(payload(3), share_a=70)).status_code == 409
    f = dict(experiment_id="demo-test", request_id="r1", actual_price=100000)
    result = c.post("/feedback", json=f).json
    assert result["simulated_hit"] is True
    assert c.post("/feedback", json=f).json == result
    assert c.post("/feedback", json=dict(f, actual_price=200000)).status_code == 409
    assert c.post("/feedback", json=dict(f, request_id="missing")).status_code == 404
    assert c.get("/stats/demo-test").json["pending"] == 1
    assert c.get("/stats/demo-test").json["users"] == 1


@pytest.mark.parametrize("bad", [{}, {"experiment_id":"ab_test"}, {"share_a":60},
    {"car":dict(payload()["car"], price=1)}, {"car":dict(payload()["car"], km=-1)},
    {"user_id":""}, {"car":dict(payload()["car"], vin="secret")}])
def test_invalid(tmp_path, bad):
    db = tmp_path / "t.db"
    c = app_at(db).test_client()
    response = c.post("/predict", json=dict(payload(), **bad) if bad else {})
    assert response.status_code == 400
    with sqlite3.connect(db) as con:
        assert con.execute("select count(*) from predictions").fetchone()[0] == 0
        assert con.execute("select status from events").fetchone()[0] == 400


def test_rollback(tmp_path):
    db = tmp_path / "t.db"
    c = app_at(db, lambda g,x: float("nan")).test_client()
    assert c.post("/predict", json=payload()).status_code == 503
    c = app_at(db).test_client()
    assert c.post("/predict", json=dict(payload(), share_a=70)).status_code == 200


def test_concurrent_replay(tmp_path):
    app = app_at(tmp_path / "t.db")
    def send(_):
        with app.test_client() as c:
            return c.post("/predict", json=payload()).json
    with ThreadPoolExecutor(4) as pool:
        assert len({str(x) for x in pool.map(send, range(8))}) == 1
    assert app.test_client().get("/stats/demo-test").json["pending"] == 1



def test_version_pin_and_negative_reaction(tmp_path):
    path = tmp_path / "t.db"
    c = app_at(path).test_client()
    assert c.post("/predict", json=payload()).status_code == 200
    result = c.post("/feedback", json=dict(experiment_id="demo-test",
                                            request_id="r1", actual_price=200000))
    assert result.json["simulated_hit"] is False
    other = create_app(path, {"A":"3","B":"4"}, lambda g,x: 1).test_client()
    assert other.post("/predict", json=payload(2)).status_code == 409


def test_unavailable_price_and_empty_body(tmp_path):
    db = tmp_path / "bad.db"
    c = app_at(db).test_client()
    assert c.post("/predict").status_code == 400
    for price in [0, -1, True, "123"]:
        assert c.post("/feedback", json=dict(experiment_id="demo-test", request_id="r1",
                                             actual_price=price)).status_code == 400
    assert c.get("/stats/demo-test").status_code == 404
    with sqlite3.connect(db) as conn:
        assert conn.execute("select count(*) from events where status=400").fetchone()[0] == 5


def test_minimal_input_and_real_models(tmp_path, monkeypatch):
    import os
    if os.getenv("AUTOVALUE_TEST_REGISTRY") != "1":
        pytest.skip("Enable only with the local verified MLflow pair")
    import src.car_api as api
    monkeypatch.setattr(api, "DB", tmp_path / "real.db")
    c = api.registry_app().test_client()
    groups = set()
    for i in range(20):
        result = c.post("/predict", json=payload(i))
        assert result.status_code == 200, result.json
        assert result.json["price_rub"] > 0
        groups.add(result.json["group"])
        if groups == {"A", "B"}:
            break
    assert groups == {"A", "B"}

