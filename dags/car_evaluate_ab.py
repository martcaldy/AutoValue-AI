"""Audit the closed AutoValue A/B experiment without repeating the release."""
from datetime import timedelta
import logging
from pathlib import Path
import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.python import PythonSensor


def call(operation):
    import requests
    token = Path("/opt/airflow/.autovalue-token").read_text("ascii").strip()
    with requests.Session() as s:
        s.trust_env = False
        r = s.post("http://host.docker.internal:5057/jobs/"+operation,
                   headers={"Authorization":"Bearer "+token},timeout=(5,120),allow_redirects=False)
    if r.status_code!=200:
        raise RuntimeError(f"{operation} HTTP {r.status_code}. See logs/ml_worker.log")
    payload = r.json()
    if payload["operation"]!=operation:
        raise ValueError("Wrong operation")
    logging.info("%s %s",operation,payload["result"])
    return payload["result"]


def wait_labels():
    return call("ab_ready")["ready"]


def confirm(ti,**context):
    audit = ti.xcom_pull(task_ids="verify_observations")
    decision = ti.xcom_pull(task_ids="verify_decision")
    live = call("ab_registry")
    if live["db_sha256"]!=audit["db_sha256"] or live["decision"]!=decision["decision"]:
        raise ValueError("Experiment changed during DAG execution")
    return live


with DAG("car_evaluate_ab",start_date=pendulum.datetime(2025,1,1,tz="Asia/Yekaterinburg"),
         schedule=None,catchup=False,max_active_runs=1,tags=["AutoValue","A/B","MLflow"],
         default_args={"owner":"autovalue-ai","retries":0}) as dag:
    wait = PythonSensor(task_id="wait_for_3200_labels",python_callable=wait_labels,
                        mode="reschedule",poke_interval=60,timeout=3600)
    audit = PythonOperator(task_id="verify_observations",python_callable=call,op_args=["ab_audit"])
    stats = PythonOperator(task_id="verify_decision",python_callable=call,op_args=["ab_decision"])
    registry = PythonOperator(task_id="verify_registry",python_callable=confirm)
    wait >> audit >> stats >> registry
