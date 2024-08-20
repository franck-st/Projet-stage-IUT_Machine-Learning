from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.etl import moteur_projet
from src.preparation import preparer_datasets


def preparer() -> None:
    moteur = moteur_projet()
    try:
        preparer_datasets(moteur)
    finally:
        moteur.dispose()


with DAG(
    dag_id="preparation_datasets",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
    tags=["etl", "datasets"],
) as dag:
    PythonOperator(task_id="preparer_datasets", python_callable=preparer)
