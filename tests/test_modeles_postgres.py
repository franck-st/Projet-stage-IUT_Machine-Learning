import os
from pathlib import Path

import pytest
from psycopg2.errors import CheckViolation, UniqueViolation
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError

from src.modeles import (
    activer_clustering,
    activer_modele,
    assurer_tables_ml,
    clustering_actif,
    enregistrer_calibration,
    enregistrer_clustering,
    enregistrer_evaluation,
    enregistrer_evaluations_clusters,
    enregistrer_evaluations_groupes,
    enregistrer_modele,
    enregistrer_profils_clusters,
    modele_actif,
)

pytestmark = pytest.mark.integration


def url_test():
    if os.environ.get("PROJECT_DATABASE_URL"):
        return os.environ["PROJECT_DATABASE_URL"]
    racine = Path(__file__).resolve().parents[1]
    valeurs = dict(
        ligne.split("=", 1)
        for ligne in (racine / ".env").read_text(encoding="utf-8").splitlines()
        if ligne and not ligne.startswith("#")
    )
    return URL.create(
        "postgresql+psycopg2",
        username=valeurs["POSTGRES_USER"],
        password=valeurs["POSTGRES_PASSWORD"],
        host="127.0.0.1",
        port=int(valeurs.get("POSTGRES_PORT", 5432)),
        database=valeurs["POSTGRES_DB"],
    )


@pytest.fixture(scope="module")
def engine():
    moteur = create_engine(url_test(), pool_pre_ping=True)
    assurer_tables_ml(moteur)
    yield moteur
    moteur.dispose()


def metriques_exemple(f1=0.5, auc=0.8, brier=0.1):
    return {
        "effectif": 100,
        "accuracy": 0.9,
        "precision": 0.5,
        "rappel": 0.5,
        "f1": f1,
        "auc": auc,
        "brier": brier,
        "matrice_confusion": {"vn": 80, "fp": 10, "fn": 5, "vp": 5},
    }


def test_registre_modele_evaluations_et_activation(engine):
    conn = engine.connect()
    transaction = conn.begin()
    try:
        modele_id = enregistrer_modele(
            conn, "test_unitaire", "test-0001", "lineaire", "modeles/test-0001.joblib", {"max_iter": 1000}
        )
        enregistrer_evaluation(conn, modele_id, "validation", metriques_exemple())
        enregistrer_evaluations_groupes(
            conn,
            modele_id,
            "validation",
            [
                {
                    "groupe_type": "genre",
                    "groupe_valeur": "F",
                    "effectif": 60,
                    "accuracy": 0.9,
                    "precision": 0.5,
                    "rappel": 0.5,
                    "f1": 0.5,
                    "auc": 0.8,
                    "brier": 0.1,
                }
            ],
        )
        enregistrer_calibration(
            conn,
            modele_id,
            "test",
            [
                {
                    "bin_id": 0,
                    "borne_inf": 0.0,
                    "borne_sup": 0.1,
                    "effectif": 50,
                    "probabilite_moyenne": 0.05,
                    "taux_observe": 0.02,
                }
            ],
            False,
        )
        lu = conn.execute(
            text("SELECT chemin_artefact, parametres FROM ml.modeles WHERE modele_id = :id"),
            {"id": modele_id},
        ).mappings().first()
        assert lu["chemin_artefact"] == "modeles/test-0001.joblib"
        assert lu["parametres"]["max_iter"] == 1000

        activer_modele(conn, modele_id)
        actif = modele_actif(conn)
        assert actif["modele_id"] == modele_id
        assert actif["metriques_validation"]["f1"] == 0.5
        assert conn.execute(text("SELECT COUNT(*) FROM ml.modeles WHERE est_actif")).scalar_one() == 1
    finally:
        transaction.rollback()
        conn.close()


def test_contraintes_partition_unicite_et_actif_unique(engine):
    conn = engine.connect()
    transaction = conn.begin()
    try:
        modele_id = enregistrer_modele(
            conn, "test_unitaire", "test-0002", "arbres", "modeles/test-0002.joblib", {}
        )
        # conn.execute enveloppe l'erreur psycopg2 dans IntegrityError (.orig).
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                enregistrer_evaluation(conn, modele_id, "annee_inconnue", metriques_exemple())
        assert isinstance(exc.value.orig, CheckViolation)
        enregistrer_evaluation(conn, modele_id, "validation", metriques_exemple())
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                enregistrer_evaluation(conn, modele_id, "validation", metriques_exemple())
        assert isinstance(exc.value.orig, UniqueViolation)

        autre_id = enregistrer_modele(
            conn, "test_unitaire", "test-0003", "arbres", "modeles/test-0003.joblib", {}
        )
        activer_modele(conn, modele_id)
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                conn.execute(
                    text("UPDATE ml.modeles SET est_actif = true WHERE modele_id = :id"),
                    {"id": autre_id},
                )
        assert isinstance(exc.value.orig, UniqueViolation)
    finally:
        transaction.rollback()
        conn.close()


def test_registre_clustering(engine):
    conn = engine.connect()
    transaction = conn.begin()
    try:
        clustering_id = enregistrer_clustering(
            conn, "test-kmeans-0001", 3, 0.42, "modeles/test-kmeans-0001.joblib", ["note_bac"]
        )
        enregistrer_evaluations_clusters(conn, clustering_id, {2: 0.31, 3: 0.42})
        enregistrer_profils_clusters(
            conn,
            clustering_id,
            [
                {
                    "cluster_id": 0,
                    "nom": "Cluster 0 : test",
                    "description": "description de test",
                    "effectif": 10,
                    "centre": {"note_bac": 12.0},
                }
            ],
        )
        activer_clustering(conn, clustering_id)
        actif = clustering_actif(conn)
        assert actif["clustering_id"] == clustering_id
        assert actif["k"] == 3
        assert conn.execute(text("SELECT COUNT(*) FROM ml.clusterings WHERE est_actif")).scalar_one() == 1
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                enregistrer_evaluations_clusters(conn, clustering_id, {3: 0.40})
        assert isinstance(exc.value.orig, UniqueViolation)
    finally:
        transaction.rollback()
        conn.close()
