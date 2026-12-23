"""Send synthetic HTTP traffic. No access to real listings or training targets."""
from datetime import datetime, timezone
from pathlib import Path
import json

import requests

URL = "http://127.0.0.1:5056"


def send(session, endpoint, payload):
    response = session.post(URL + endpoint, json=payload, timeout=30)
    if not response.ok:
        raise RuntimeError((response.status_code, response.text))
    return response.json()


def main():
    folder = Path(__file__).resolve().parents[1] / "docs/reports/router"
    folder.mkdir(parents=True, exist_ok=True)
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with requests.Session() as session:
        health = session.get(URL+"/health", timeout=5).json()
        if health["mode"] != "synthetic":
            raise RuntimeError("Wrong service")
        report = {"run": run, "health": health, "series": []}
        for share in (50, 70):
            exp = f"demo-{share}-{run}"
            samples = {}
            for i in range(20):
                car = dict(brand="toyota", model="Camry", made=2018, km=85000+i*1500,
                           region="Свердловская область", date="2025-01-15",
                           transmission="automatic", body="sedan", engine="petrol",
                           drive="front", power=181, liters=2.5, steering="left")
                key = dict(experiment_id=exp, request_id=f"req-{i:02}")
                payload = dict(**key, user_id=f"user-{i:02}", car=car, share_a=share)
                result = send(session, "/predict", payload)
                arm = result["group"]
                if result["version"] != health["versions"][arm] or result["price_rub"] <= 0:
                    raise ValueError(result)
                if not i and send(session, "/predict", payload) != result:
                    raise ValueError("Replay mismatch")
                label = dict(**key, actual_price=2100000-i*9000)
                feedback = send(session, "/feedback", label)
                if not i and send(session, "/feedback", label) != feedback:
                    raise ValueError("Feedback mismatch")
                samples.setdefault(arm, dict(input=payload, prediction=result,
                                             synthetic_price=label["actual_price"], feedback=feedback))
            stats = session.get(URL+"/stats/"+exp, timeout=5).json()
            counts = {r["arm"]: r["users"] for r in stats["groups"]}
            if (counts != {"A":share//5,"B":20-share//5} or stats["pending"]
                    or sum(r["predictions"] for r in stats["groups"]) != 20):
                raise ValueError(stats)
            print(exp, counts, "pending", stats["pending"])
            report["series"].append(dict(stats=stats, examples=samples))
    output = folder / f"{run}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()

