from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.etl import moteur_projet
from src.modeles import entrainer_clustering, entrainer_et_evaluer
from src.resultats import publier_resultats


def entrainer_modeles() -> None:
    moteur = moteur_projet()
    try:
        print(entrainer_et_evaluer(moteur))
    finally:
        moteur.dispose()


def clusterer_profils() -> None:
    moteur = moteur_projet()
    try:
        print(entrainer_clustering(moteur))
    finally:
        moteur.dispose()


def publier() -> None:
    moteur = moteur_projet()
    try:
        print(publier_resultats(moteur))
    finally:
        moteur.dispose()


with DAG(
    dag_id="entrainement_evaluation",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
    tags=["ml", "modeles"],
) as dag:
    modeles = PythonOperator(task_id="entrainer_evaluer_modeles", python_callable=entrainer_modeles)
    clustering = PythonOperator(task_id="clustering_profils", python_callable=clusterer_profils)
    publication = PythonOperator(task_id="publier_resultats", python_callable=publier)
    # Séquentiel : une seule initialisation DDL à la fois, et la publication
    # lit le modèle et le clustering actifs laissés par les deux tâches.
    modeles >> clustering >> publication
