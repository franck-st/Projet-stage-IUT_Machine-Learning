import os
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from src.etl import ErreurQualiteDonnees, assurer_schema, batch_id
from src.generateur_donnees import generer_donnees
from src.ingestion import (
    charger_candidatures,
    charger_candidatures_tx,
    charger_sessions_tx,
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
    assurer_schema(moteur)
    yield moteur
    moteur.dispose()


def compter(conn, table: str, lot: str) -> int:
    return conn.execute(
        text(f"SELECT COUNT(*) FROM {table} WHERE batch_id = :lot"),
        {"lot": lot},
    ).scalar_one()


def test_double_ingestion_sans_doublons(engine, tmp_path):
    generer_donnees([2024], 200, 123, tmp_path, "mixte")
    chemin_candidatures = tmp_path / "candidatures_2024.csv"
    chemin_formations = tmp_path / "formations_2024.csv"
    chemin_sessions = tmp_path / "sessions_2024.xlsx"
    lot_candidatures = batch_id(chemin_candidatures)
    lot_formations = batch_id(chemin_formations)
    lot_sessions = batch_id(chemin_sessions)
    brut_sessions = pd.read_excel(chemin_sessions)

    conn = engine.connect()
    transaction = conn.begin()
    try:
        charger_sessions_tx(conn, tmp_path, "test")
        charger_candidatures_tx(conn, tmp_path, "test")
        charger_sessions_tx(conn, tmp_path, "test")
        charger_candidatures_tx(conn, tmp_path, "test")

        assert compter(conn, "brut.candidatures_brutes", lot_candidatures) == 202
        assert compter(conn, "nettoye.candidatures", lot_candidatures) == 200
        assert compter(conn, "brut.formations_brutes", lot_formations) == 40
        assert compter(conn, "nettoye.formations", lot_formations) == 40
        assert compter(conn, "brut.entrainements_bruts", lot_sessions) == len(brut_sessions)
        assert compter(conn, "nettoye.sessions_entrainement", lot_sessions) == len(
            brut_sessions.drop_duplicates("session_id")
        )
    finally:
        transaction.rollback()
        conn.close()

    with engine.connect() as conn:
        assert compter(conn, "brut.candidatures_brutes", lot_candidatures) == 0
        assert compter(conn, "nettoye.candidatures", lot_candidatures) == 0
        assert compter(conn, "brut.entrainements_bruts", lot_sessions) == 0


def test_anomalie_grave_est_journalisee(engine, tmp_path):
    generer_donnees([2024], 50, 321, tmp_path, "csv")
    chemin = tmp_path / "candidatures_2024.csv"
    candidatures = pd.read_csv(chemin, dtype=str)
    candidatures["formation_code"] = "INCONNUE"
    candidatures.to_csv(chemin, index=False)
    lot = batch_id(chemin)

    with pytest.raises(ErreurQualiteDonnees) as erreur:
        charger_candidatures(engine, tmp_path)
    assert erreur.value.controle["gravite"] == "bloquant"

    with engine.connect() as conn:
        assert compter(conn, "brut.candidatures_brutes", lot) == 0
        assert compter(conn, "nettoye.candidatures", lot) == 0
        controles = conn.execute(
            text(
                "SELECT COUNT(*) FROM qualite.controles "
                "WHERE batch_id = :lot AND statut = 'echec'"
            ),
            {"lot": lot},
        ).scalar_one()
        assert controles == 1

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM qualite.controles WHERE batch_id = :lot"), {"lot": lot})
