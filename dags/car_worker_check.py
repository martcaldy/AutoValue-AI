"""Read-only integration test for the Windows AutoValue worker."""
from datetime import timedelta
import logging
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator


def worker_request(operation):
    import requests
    url = "http://host.docker.internal:5057"
    with requests.Session() as session:
        session.trust_env = False
        if operation=="health":
            response = session.get(url+"/health",timeout=10,allow_redirects=False)
        else:
            key = Path("/opt/airflow/.autovalue-token").read_text("ascii").strip()
            response = session.post(url+"/jobs/"+operation,timeout=(5,120),
                                    allow_redirects=False,headers={"Authorization":"Bearer "+key})
        if response.status_code!=200:
            raise RuntimeError(f"Worker {operation} returned HTTP {response.status_code}")
        data = response.json()
    if operation=="health":
        if data!={"service":"autovalue-worker","ok":True}:
            raise ValueError("Wrong worker")
        return data
    if data["operation"]!=operation:
        raise ValueError("Mismatched response")
    result = data["result"]
    logging.info("AutoValue %s %s",operation,result)
    if operation=="registry":
        if result["model"]!="car-price-rub" or result["production"]!="2":
            raise ValueError("Unexpected production model")
    else:
        simulated = operation=="simulated"
        if (result["simulated"] is not simulated or result["drift"] is not simulated
                or result["shift_km"]!=(50000 if simulated else 0)
                or result["reference_count"]!=166806 or result["current_count"]!=166805):
            raise ValueError("Unexpected mileage test result")
    return result


with DAG("car_worker_check",start_date=pendulum.datetime(2025,1,1,tz="Asia/Yekaterinburg"),
         schedule=None,catchup=False,max_active_runs=1,tags=["AutoValue","Diagnostics"],
         default_args={"owner":"autovalue-ai","retries":0}) as dag:
    health, registry, control, simulated = [
        PythonOperator(task_id=name,python_callable=worker_request,
                       op_args=[name],execution_timeout=timedelta(minutes=3))
        for name in ("health","registry","control","simulated")
    ]
    health >> registry >> control >> simulated
