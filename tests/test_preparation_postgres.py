import os
from pathlib import Path

import pandas as pd
import pytest
from psycopg2.errors import CheckViolation
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from src.etl import assurer_schema
from src.generateur_donnees import generer_donnees
from src.ingestion import charger_candidatures_tx, charger_sessions_tx
from src.preparation import assurer_tables_datasets, preparer_annee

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
    assurer_schema(moteur)
    assurer_tables_datasets(moteur)
    yield moteur
    moteur.dispose()


def jeu_prefixe(tmp_path, annee=2024, volume=200, graine=123):
    # Identifiants préfixés "T-" : les lignes de test ne touchent jamais aux
    # lignes réelles, même à l'intérieur de la transaction.
    generer_donnees([annee], volume, graine, tmp_path, "csv")
    fichiers = {
        f"formations_{annee}.csv": ["formation_code"],
        f"candidatures_{annee}.csv": ["candidature_id", "candidat_id", "formation_code"],
        f"sessions_{annee}.csv": ["session_id", "candidat_id"],
    }
    for nom, colonnes in fichiers.items():
        chemin = tmp_path / nom
        df = pd.read_csv(chemin, dtype=str)
        for colonne in colonnes:
            df[colonne] = df[colonne].map(lambda v: f"T-{v}" if pd.notna(v) else v)
        df.to_csv(chemin, index=False)
    return tmp_path


def compter(conn, sql, **params):
    return conn.execute(text(sql), params).scalar_one()


def test_double_preparation_sans_doublon(engine, tmp_path):
    jeu = jeu_prefixe(tmp_path)
    conn = engine.connect()
    transaction = conn.begin()
    try:
        charger_sessions_tx(conn, jeu, "test")
        charger_candidatures_tx(conn, jeu, "test")
        preparer_annee(conn, 2024)
        premiere = compter(
            conn,
            "SELECT COUNT(*) FROM pret_analyse.dataset_admission "
            "WHERE annee = 2024 AND candidature_id LIKE 'T-%'",
        )
        preparer_annee(conn, 2024)
        seconde = compter(
            conn,
            "SELECT COUNT(*) FROM pret_analyse.dataset_admission "
            "WHERE annee = 2024 AND candidature_id LIKE 'T-%'",
        )
        assert premiere == 200
        assert seconde == premiere
        assert compter(
            conn,
            "SELECT COUNT(*) - COUNT(DISTINCT candidature_id) "
            "FROM pret_analyse.dataset_admission WHERE annee = 2024",
        ) == 0
        assert compter(
            conn,
            "SELECT COUNT(*) - COUNT(DISTINCT (candidat_id, annee)) "
            "FROM pret_analyse.dataset_profil WHERE annee = 2024",
        ) == 0
        partitions = conn.execute(
            text("SELECT DISTINCT partition FROM pret_analyse.dataset_admission WHERE annee = 2024")
        ).scalars().all()
        assert partitions == ["test"]
        assert compter(
            conn,
            "SELECT COUNT(*) FROM pret_analyse.dataset_profil "
            "WHERE annee = 2024 AND candidat_id LIKE 'T-%'",
        ) == 200
    finally:
        transaction.rollback()
        conn.close()

    with engine.connect() as conn:
        assert compter(
            conn, "SELECT COUNT(*) FROM pret_analyse.dataset_admission WHERE candidature_id LIKE 'T-%'"
        ) == 0
        assert compter(
            conn, "SELECT COUNT(*) FROM nettoye.candidatures WHERE candidature_id LIKE 'T-%'"
        ) == 0


def test_erreur_annule_le_lot_de_l_annee(engine, tmp_path, monkeypatch):
    jeu = jeu_prefixe(tmp_path, graine=321)
    conn = engine.connect()
    transaction = conn.begin()
    try:
        charger_sessions_tx(conn, jeu, "test")
        charger_candidatures_tx(conn, jeu, "test")
        preparer_annee(conn, 2024)
        avant = compter(conn, "SELECT COUNT(*) FROM pret_analyse.dataset_admission WHERE annee = 2024")
        with monkeypatch.context() as m:
            # Une partition invalide fait échouer l'insertion après le DELETE.
            m.setattr("src.preparation.partition_de", lambda annee: "inconnue")
            with pytest.raises(CheckViolation):
                with conn.begin_nested():
                    preparer_annee(conn, 2024)
        apres = compter(conn, "SELECT COUNT(*) FROM pret_analyse.dataset_admission WHERE annee = 2024")
        assert apres == avant
    finally:
        transaction.rollback()
        conn.close()


def test_agregats_en_base_suivent_la_regle_des_dates(engine, tmp_path):
    jeu = jeu_prefixe(tmp_path, graine=456)
    conn = engine.connect()
    transaction = conn.begin()
    try:
        charger_sessions_tx(conn, jeu, "test")
        charger_candidatures_tx(conn, jeu, "test")
        preparer_annee(conn, 2024)
        # Recalcul indépendant en SQL : sessions terminées et date_session
        # strictement antérieure à date_concours, tous millésimes confondus.
        ecarts = compter(
            conn,
            """
            WITH attendus AS (
                SELECT c.candidature_id,
                       COUNT(s.session_id) FILTER (WHERE s.termine = 1) AS nb,
                       AVG(s.score_sur20) FILTER (WHERE s.termine = 1) AS moy,
                       COALESCE(SUM(s.duree_minutes) FILTER (WHERE s.termine = 1), 0) AS duree
                FROM nettoye.candidatures c
                LEFT JOIN nettoye.sessions_entrainement s
                  ON s.candidat_id = c.candidat_id
                 AND s.date_session < c.date_concours
                WHERE c.annee = 2024 AND c.candidature_id LIKE 'T-%'
                GROUP BY c.candidature_id
            ),
            dataset AS (
                SELECT * FROM pret_analyse.dataset_admission
                WHERE annee = 2024 AND candidature_id LIKE 'T-%'
            )
            SELECT COUNT(*)
            FROM attendus a
            FULL OUTER JOIN dataset d
              ON d.candidature_id = a.candidature_id
            WHERE a.candidature_id IS NULL
               OR d.candidature_id IS NULL
               OR a.nb IS DISTINCT FROM d.nb_sessions_terminees
               OR a.duree IS DISTINCT FROM d.duree_totale_minutes
               OR (a.moy IS NULL) <> (d.moyenne_scores IS NULL)
               OR (a.moy IS NOT NULL AND ABS(a.moy - d.moyenne_scores) > 0.01)
            """,
        )
        assert ecarts == 0
    finally:
        transaction.rollback()
        conn.close()
