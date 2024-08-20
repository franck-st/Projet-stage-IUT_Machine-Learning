import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.etl import moteur_projet
from src.ingestion import charger_candidatures


def charger() -> None:
    moteur = moteur_projet()
    try:
        repertoire = Path(os.environ.get("DATA_DIR", "/opt/airflow/data")) / "entree"
        charger_candidatures(moteur, repertoire)
    finally:
        moteur.dispose()


with DAG(
    dag_id="ingestion_candidatures",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
    tags=["etl", "candidatures"],
) as dag:
    PythonOperator(task_id="charger_candidatures", python_callable=charger)
