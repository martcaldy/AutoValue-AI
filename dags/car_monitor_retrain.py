"""AutoValue retraining. A simulated trigger never changes the training inputs."""
from datetime import timedelta
import logging
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.models.param import Param
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.empty import EmptyOperator


def call(operation):
    import requests
    key = Path("/opt/airflow/.autovalue-token").read_text("ascii").strip()
    with requests.Session() as s:
        s.trust_env = False
        r = s.post("http://host.docker.internal:5057/jobs/"+operation,
                   headers={"Authorization":"Bearer "+key},allow_redirects=False,timeout=(5,960))
    if r.status_code!=200:
        raise RuntimeError(f"Worker {operation}: HTTP {r.status_code}. See logs/ml_worker.log")
    response = r.json()
    if response["operation"]!=operation:
        raise ValueError("Wrong worker response")
    logging.info("AutoValue %s %s",operation,response["result"])
    return response["result"]


def monitor(params,**context):
    control = call("control")
    if control["drift"]:
        raise ValueError("Control drift")
    result = call("simulated") if params["simulate"] else control
    if result["simulated"]!=params["simulate"]:
        raise ValueError("Unexpected scenario")
    return result


def branch(ti,**context):
    signal = ti.xcom_pull(task_ids="check_drift")
    if not signal["drift"]:
        logging.info("NO_DRIFT: training skipped")
        return "no_drift"
    if ti.xcom_pull(task_ids="check_inputs")["already_staged"]:
        logging.info("Existing Staging for this window. No duplicate training.")
        return "already_staged"
    return "pycaret_train"


def quality():
    return "register_staging" if call("quality")["approved"] else "keep_production"


with DAG("car_monitor_retrain",start_date=pendulum.datetime(2025,1,1,tz="Asia/Yekaterinburg"),
         schedule=None,catchup=False,max_active_runs=1,tags=["AutoValue","PyCaret","MLflow"],
         default_args={"owner":"autovalue-ai","retries":0,"execution_timeout":timedelta(minutes=18)},
         params={"simulate":Param(False,type="boolean",title="Add 50 000 km to a copy of control")}) as dag:
    check = PythonOperator(task_id="check_inputs",python_callable=call,op_args=["preflight"])
    drift = PythonOperator(task_id="check_drift",python_callable=monitor)
    route = BranchPythonOperator(task_id="drift_decision",python_callable=branch)
    skip = EmptyOperator(task_id="no_drift")
    existing = EmptyOperator(task_id="already_staged")
    train = PythonOperator(task_id="pycaret_train",python_callable=call,op_args=["train"])
    gate = BranchPythonOperator(task_id="quality_gate",python_callable=quality)
    stage = PythonOperator(task_id="register_staging",python_callable=call,op_args=["stage"])
    keep = EmptyOperator(task_id="keep_production")
    finish = EmptyOperator(task_id="finish",trigger_rule="none_failed_min_one_success")
    check >> drift >> route >> [skip,existing,train]
    train >> gate >> [stage,keep]
    [skip,existing,stage,keep] >> finish
