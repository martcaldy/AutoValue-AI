"""
AutoValue AI.

Проверка работоспособности инфраструктуры Airflow.
"""

import logging
import platform

from pathlib import Path

import airflow
import pendulum

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator


def check_environment():

    logging.info("=" * 60)
    logging.info("AUTOVALUE AI")
    logging.info("Проверка окружения Apache Airflow")
    logging.info("=" * 60)

    logging.info(
        "Версия Python: %s",
        platform.python_version(),
    )

    logging.info(
        "Версия Airflow: %s",
        airflow.__version__,
    )

    logging.info(
        "Операционная система: %s",
        platform.system(),
    )

    if not platform.python_version().startswith("3.11."):

        raise RuntimeError(
            "Неожиданная версия Python"
        )

    if airflow.__version__ != "2.10.5":

        raise RuntimeError(
            "Неожиданная версия Airflow"
        )

    logging.info(
        "Проверка окружения успешно пройдена"
    )


def check_dags_directory():

    directory = Path(
        "/opt/autovalue/dags"
    )

    logging.info(
        "Проверяемый каталог: %s",
        directory,
    )

    if not directory.is_dir():

        raise FileNotFoundError(
            "Каталог DAG не найден"
        )

    files = sorted(
        directory.glob("*.py")
    )

    logging.info(
        "Количество Python-файлов: %s",
        len(files),
    )

    for file in files:

        logging.info(
            "Обнаружен файл: %s",
            file.name,
        )

    if not (
        directory / "car_infra_check.py"
    ).is_file():

        raise FileNotFoundError(
            "Проверочный DAG отсутствует"
        )

    logging.info(
        "Каталог DAG успешно подключён"
    )


with DAG(

    dag_id="car_infra_check",

    description=(
        "AutoValue AI infrastructure check"
    ),

    start_date=pendulum.datetime(
        2025,
        1,
        1,
        tz="Asia/Yekaterinburg",
    ),

    schedule=None,

    catchup=False,

    max_active_runs=1,

    default_args={
        "owner": "autovalue-ai",
        "retries": 0,
    },

    tags=[
        "AutoValue",
        "Infrastructure",
        "Diagnostics",
    ],

) as dag:

    start = EmptyOperator(
        task_id="start",
    )

    environment = PythonOperator(

        task_id="check_environment",

        python_callable=check_environment,

    )

    directory = PythonOperator(

        task_id="check_dags_directory",

        python_callable=check_dags_directory,

    )

    finish = EmptyOperator(
        task_id="finish",
    )

    start >> environment >> directory >> finish