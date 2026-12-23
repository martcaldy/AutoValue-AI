import pytest
pytest.importorskip("flask")
from src.ab_replay import build_app, transaction, MODEL, audit


@pytest.fixture
def sample(tmp_path):
    rows = [dict(request_id=str(i), date="2025-05-01", features=dict.fromkeys(MODEL, i))
            for i in range(40)]
    return tmp_path / "temp.sqlite", rows


def client(path, rows, value=115):
    app = build_app(path, rows, 20, lambda arm, xs: [value]*len(xs), "secret")
    def send(endpoint, part, status=200):
        response = app.test_client().post("/"+endpoint, headers={"Authorization":"secret"},
            json=dict(experiment_id="car-ab-v1", rows=part))
        assert response.status_code == status
        return response.get_json()
    return send


def test_resume(sample):
    path, rows = sample
    send = client(path, rows)
    labels = [dict(request_id=str(i), actual_price=100) for i in range(40)]
    send("feedback", labels[:20], 409)
    first = send("predict", rows[:20])
    assert sum(r["arm"]=="A" for r in first)==10
    send = client(path, rows, 80)
    assert first == send("predict", rows[:20])
    send("predict", rows[20:])
    send("feedback", labels[:20])
    send("feedback", labels[:20])
    send("feedback", [dict(r, actual_price=101) for r in labels[:20]], 409)
    send("feedback", labels[20:])
    assert audit(path, rows, labels)["counts"] == {"A":20,"B":20}
    with transaction(path) as db:
        assert db.execute("select sum(simulated_hit) from feedback").fetchone()[0]==20
        db.execute("update feedback set simulated_hit=0")
    with pytest.raises(ValueError):
        audit(path, rows, labels)


def test_reject_and_rollback(sample):
    path, rows = sample
    send = client(path, rows, -1)
    send("predict", [], 400)
    send("predict", rows[20:], 409)
    send("predict", [dict(r, price=100) for r in rows[:20]], 409)
    send("predict", rows[:20], 500)
    with transaction(path) as db:
        assert not db.execute("select count(*) from assignments").fetchone()[0]
        assert db.execute("select count(*) from events").fetchone()[0]==4
