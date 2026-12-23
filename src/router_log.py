"""Read-only console view for the local technical demonstration."""
import argparse
from contextlib import closing
import json
import sqlite3

from src.car_api import DB


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment")
    args = parser.parse_args()
    with closing(sqlite3.connect(DB.as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        print("AutoValue AI | Синтетический трафик | Реакция рассчитана по допуску ±15%")
        for r in db.execute("""
            SELECT experiment_id, arm, version, COUNT(DISTINCT user_id) users,
                   COUNT(*) predictions, COUNT(f.actual_price) labels,
                   ROUND(AVG(latency_ms),1) latency_ms
            FROM predictions p LEFT JOIN feedback f USING(experiment_id, request_id)
            GROUP BY experiment_id, arm, version ORDER BY experiment_id, arm
        """):
            print(dict(r))
        if args.experiment:
            rows = db.execute("""
                SELECT request_id,user_id,arm,version,price_rub,actual_price,
                       error_rub,simulated_hit,p.created_at,latency_ms,features
                FROM predictions p LEFT JOIN feedback f USING(experiment_id,request_id)
                WHERE experiment_id=? ORDER BY p.created_at
            """, (args.experiment,)).fetchall()
            if not rows:
                raise SystemExit("Серия не найдена")
            print("Признаки первой заявки", json.loads(rows[0]["features"]))
            print("UTC | запрос | пользователь | группа | версия | прогноз | метка | ошибка | реакция | мс")
            for r in rows:
                print(r["created_at"], *r[:8], r["latency_ms"], sep=" | ")
        print("События всех серий")
        for row in db.execute("SELECT status,result,count(*) n FROM events GROUP BY status,result"):
            print(dict(row))


if __name__ == "__main__":
    main()

