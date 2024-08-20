import os
from datetime import datetime, timezone
from pathlib import Path

import pytest
from psycopg2.errors import CheckViolation, ForeignKeyViolation, UniqueViolation
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError

from src.modeles import assurer_tables_ml
from src.resultats import (
    assurer_tables_resultats,
    desactiver_recommandations,
    upsert_chances,
    upsert_profils,
    upsert_recommandations,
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
    assurer_tables_resultats(moteur)
    yield moteur
    moteur.dispose()


def ids_actifs(conn):
    modele = conn.execute(
        text("SELECT modele_id, version FROM ml.modeles WHERE est_actif")
    ).mappings().first()
    clustering = conn.execute(
        text("SELECT clustering_id, version FROM ml.clusterings WHERE est_actif")
    ).mappings().first()
    assert modele is not None and clustering is not None
    return modele, clustering


def ligne_chance(modele, **remplacements):
    ligne = {
        "candidature_id": "TEST-CH-1",
        "candidat_id": "TEST-CAND-CH",
        "formation_code": "GI-N1",
        "annee": 2024,
        "modele_id": modele["modele_id"],
        "modele_version": modele["version"],
        "probabilite": 0.5,
        "borne_basse": 0.4,
        "borne_haute": 0.6,
        "marge_erreur": 0.1,
    }
    ligne.update(remplacements)
    return ligne


SQL_INSERT_CHANCE = text(
    "INSERT INTO ml.chances_admission (candidature_id, candidat_id, formation_code, annee, "
    "modele_id, modele_version, probabilite, borne_basse, borne_haute, marge_erreur) "
    "VALUES (:candidature_id, :candidat_id, :formation_code, :annee, :modele_id, "
    ":modele_version, :probabilite, :borne_basse, :borne_haute, :marge_erreur)"
)


def test_contraintes_chances_admission(engine):
    conn = engine.connect()
    transaction = conn.begin()
    try:
        modele, _ = ids_actifs(conn)
        conn.execute(SQL_INSERT_CHANCE, ligne_chance(modele))

        # 0 <= borne_basse <= probabilite <= borne_haute <= 1.
        for remplacements in [
            {"borne_basse": 0.7},  # borne_basse > probabilite
            {"borne_basse": -0.1},  # borne_basse < 0
            {"borne_haute": 0.4},  # borne_haute < probabilite
            {"borne_haute": 1.2},  # borne_haute > 1
            {"probabilite": 1.5, "borne_haute": 1.5},  # probabilite > 1
            {"marge_erreur": -0.1},  # marge négative
        ]:
            with pytest.raises(IntegrityError) as exc:
                with conn.begin_nested():
                    conn.execute(
                        SQL_INSERT_CHANCE,
                        ligne_chance(modele, candidature_id="TEST-CH-KO", **remplacements),
                    )
            assert isinstance(exc.value.orig, CheckViolation), remplacements

        # Clé primaire (candidature_id, modele_version).
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                conn.execute(SQL_INSERT_CHANCE, ligne_chance(modele))
        assert isinstance(exc.value.orig, UniqueViolation)

        # Clé étrangère vers ml.modeles.
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                conn.execute(
                    SQL_INSERT_CHANCE,
                    ligne_chance(modele, candidature_id="TEST-CH-FK", modele_id=999999999),
                )
        assert isinstance(exc.value.orig, ForeignKeyViolation)
    finally:
        transaction.rollback()
        conn.close()


def test_upsert_chances_sans_doublon(engine):
    conn = engine.connect()
    transaction = conn.begin()
    try:
        modele, _ = ids_actifs(conn)
        date1 = datetime(2024, 1, 1, tzinfo=timezone.utc)
        date2 = datetime(2024, 1, 2, tzinfo=timezone.utc)

        def lignes(probabilite, date_calcul):
            return [
                (
                    "TEST-CH-UP",
                    "TEST-CAND-CH",
                    "GI-N1",
                    2024,
                    modele["modele_id"],
                    modele["version"],
                    probabilite,
                    round(max(0.0, probabilite - 0.1), 6),
                    round(min(1.0, probabilite + 0.1), 6),
                    0.1,
                    date_calcul,
                )
            ]

        upsert_chances(conn, lignes(0.5, date1))
        upsert_chances(conn, lignes(0.7, date2))
        lus = conn.execute(
            text(
                "SELECT probabilite, borne_basse, borne_haute, marge_erreur, date_calcul "
                "FROM ml.chances_admission WHERE candidature_id = 'TEST-CH-UP'"
            )
        ).mappings().all()
        # Même clé : une seule ligne, valeurs et date mises à jour, aucun doublon.
        assert len(lus) == 1
        assert lus[0]["probabilite"] == pytest.approx(0.7)
        assert lus[0]["borne_basse"] == pytest.approx(0.6)
        assert lus[0]["borne_haute"] == pytest.approx(0.8)
        assert lus[0]["date_calcul"] == date2
    finally:
        transaction.rollback()
        conn.close()


def test_contraintes_profils_et_recommandations(engine):
    conn = engine.connect()
    transaction = conn.begin()
    try:
        modele, clustering = ids_actifs(conn)
        conn.execute(
            text(
                "INSERT INTO ml.profils_candidats (candidat_id, annee, clustering_id, "
                "clustering_version, cluster_id, profil, description, points_a_travailler) "
                "VALUES ('TEST-CAND-PR', 2024, :cid, :cv, 0, 'profil test', 'description test', "
                "'points test')"
            ),
            {"cid": clustering["clustering_id"], "cv": clustering["version"]},
        )
        # Clé primaire (candidat_id, annee, clustering_version).
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                conn.execute(
                    text(
                        "INSERT INTO ml.profils_candidats (candidat_id, annee, clustering_id, "
                        "clustering_version, cluster_id, profil, description, points_a_travailler) "
                        "VALUES ('TEST-CAND-PR', 2024, :cid, :cv, 1, 'p', 'd', 't')"
                    ),
                    {"cid": clustering["clustering_id"], "cv": clustering["version"]},
                )
        assert isinstance(exc.value.orig, UniqueViolation)
        # Clé étrangère vers ml.clusterings.
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                conn.execute(
                    text(
                        "INSERT INTO ml.profils_candidats (candidat_id, annee, clustering_id, "
                        "clustering_version, cluster_id, profil, description, points_a_travailler) "
                        "VALUES ('TEST-CAND-PR2', 2024, 999999999, 'v', 0, 'p', 'd', 't')"
                    )
                )
        assert isinstance(exc.value.orig, ForeignKeyViolation)

        sql_rec = text(
            "INSERT INTO ml.recommandations_formations (candidat_id, annee, formation_code, "
            "modele_id, modele_version, rang_conseil, probabilite, borne_basse, borne_haute, "
            "marge_erreur, motif, est_conseille) VALUES ('TEST-CAND-REC', 2024, :formation, "
            ":mid, :mv, :rang, 0.5, 0.4, 0.6, 0.1, 'motif test', true)"
        )
        params = {"mid": modele["modele_id"], "mv": modele["version"]}
        conn.execute(sql_rec, dict(params, formation="GI-N1", rang=1))
        # rang_conseil doit être entre 1 et 3.
        for rang in (0, 4):
            with pytest.raises(IntegrityError) as exc:
                with conn.begin_nested():
                    conn.execute(sql_rec, dict(params, formation=f"KO-{rang}", rang=rang))
            assert isinstance(exc.value.orig, CheckViolation)
        # Fourchette invalide.
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                conn.execute(
                    text(
                        "INSERT INTO ml.recommandations_formations (candidat_id, annee, "
                        "formation_code, modele_id, modele_version, rang_conseil, probabilite, "
                        "borne_basse, borne_haute, marge_erreur, motif, est_conseille) VALUES "
                        "('TEST-CAND-REC', 2024, 'KO-F', :mid, :mv, 2, 0.5, 0.9, 0.6, 0.1, "
                        "'motif', true)"
                    ),
                    params,
                )
        assert isinstance(exc.value.orig, CheckViolation)
        # Garde-fou : deux lignes actives au même rang pour un même candidat/version.
        with pytest.raises(IntegrityError) as exc:
            with conn.begin_nested():
                conn.execute(sql_rec, dict(params, formation="GI-N3", rang=1))
        assert isinstance(exc.value.orig, UniqueViolation)
    finally:
        transaction.rollback()
        conn.close()


def test_upsert_recommandations_et_drapeau_est_conseille(engine):
    conn = engine.connect()
    transaction = conn.begin()
    try:
        modele, _ = ids_actifs(conn)
        version = modele["version"]
        date_calcul = datetime(2024, 1, 1, tzinfo=timezone.utc)

        def lignes(candidat, version_lot, top):
            return [
                (
                    candidat,
                    2024,
                    formation,
                    modele["modele_id"],
                    version_lot,
                    rang,
                    probabilite,
                    round(max(0.0, probabilite - 0.1), 6),
                    round(min(1.0, probabilite + 0.1), 6),
                    0.1,
                    "motif test",
                    True,
                    date_calcul,
                )
                for formation, rang, probabilite in top
            ]

        def actifs(candidat):
            return conn.execute(
                text(
                    "SELECT formation_code, rang_conseil, modele_version FROM "
                    "ml.recommandations_formations WHERE candidat_id = :c AND est_conseille "
                    "ORDER BY rang_conseil"
                ),
                {"c": candidat},
            ).all()

        def total(candidat):
            return conn.execute(
                text(
                    "SELECT COUNT(*) FROM ml.recommandations_formations WHERE candidat_id = :c"
                ),
                {"c": candidat},
            ).scalar_one()

        # Premier lot : top 3 du candidat A.
        desactiver_recommandations(conn, 2024, ["TEST-REC-A"])
        upsert_recommandations(
            conn, lignes("TEST-REC-A", version, [("F1", 1, 0.9), ("F2", 2, 0.8), ("F3", 3, 0.7)])
        )
        assert [(f, r) for f, r, _ in actifs("TEST-REC-A")] == [("F1", 1), ("F2", 2), ("F3", 3)]

        # Rerun avec un top 3 différent : F1 sort du top, F4 entre. Aucun DELETE :
        # F1 reste en historique avec est_conseille = false. Exactement trois
        # lignes actives après ces deux publications au top 3 changé.
        desactiver_recommandations(conn, 2024, ["TEST-REC-A"])
        upsert_recommandations(
            conn, lignes("TEST-REC-A", version, [("F2", 1, 0.85), ("F4", 2, 0.8), ("F3", 3, 0.75)])
        )
        assert total("TEST-REC-A") == 4
        assert len(actifs("TEST-REC-A")) == 3
        assert [(f, r) for f, r, _ in actifs("TEST-REC-A")] == [("F2", 1), ("F4", 2), ("F3", 3)]
        historique = conn.execute(
            text(
                "SELECT formation_code, est_conseille FROM ml.recommandations_formations "
                "WHERE candidat_id = 'TEST-REC-A' AND NOT est_conseille"
            )
        ).all()
        assert [(f, e) for f, e in historique] == [("F1", False)]

        # Rerun identique : même compte, toujours trois lignes actives.
        desactiver_recommandations(conn, 2024, ["TEST-REC-A"])
        upsert_recommandations(
            conn, lignes("TEST-REC-A", version, [("F2", 1, 0.85), ("F4", 2, 0.8), ("F3", 3, 0.75)])
        )
        assert total("TEST-REC-A") == 4
        assert len(actifs("TEST-REC-A")) == 3

        # Un autre candidat n'est pas touché par le lot de A.
        desactiver_recommandations(conn, 2024, ["TEST-REC-B"])
        upsert_recommandations(conn, lignes("TEST-REC-B", version, [("F1", 1, 0.6)]))
        desactiver_recommandations(conn, 2024, ["TEST-REC-A"])
        upsert_recommandations(conn, lignes("TEST-REC-A", version, [("F2", 1, 0.85)]))
        assert [(f, r) for f, r, _ in actifs("TEST-REC-B")] == [("F1", 1)]

        # Nouvelle version de modèle : l'ancien top 3 passe en historique, seules
        # les trois lignes de la nouvelle version restent actives.
        desactiver_recommandations(conn, 2024, ["TEST-REC-A"])
        upsert_recommandations(
            conn,
            lignes(
                "TEST-REC-A",
                "version-future",
                [("F7", 1, 0.9), ("F8", 2, 0.8), ("F9", 3, 0.7)],
            ),
        )
        actifs_a = actifs("TEST-REC-A")
        assert [(f, r) for f, r, _ in actifs_a] == [("F7", 1), ("F8", 2), ("F9", 3)]
        assert {v for _, _, v in actifs_a} == {"version-future"}
        # 4 lignes de l'ancienne version (F1 historique + F2, F3, F4) + 3 lignes
        # de la nouvelle version : l'historique est conservé, aucun DELETE.
        assert total("TEST-REC-A") == 7

        # Invariant global après toutes ces publications : jamais plus de trois
        # lignes actives par candidat et par année, toutes versions confondues
        # (drapeau est_conseille + index unique partiel).
        departs = conn.execute(
            text(
                "SELECT candidat_id, annee, COUNT(*) AS n FROM ml.recommandations_formations "
                "WHERE est_conseille AND candidat_id LIKE 'TEST-REC-%' "
                "GROUP BY candidat_id, annee HAVING COUNT(*) > 3"
            )
        ).all()
        assert departs == []
        assert len(actifs("TEST-REC-A")) == 3
    finally:
        transaction.rollback()
        conn.close()


def test_upsert_profils_sans_doublon(engine):
    conn = engine.connect()
    transaction = conn.begin()
    try:
        _, clustering = ids_actifs(conn)
        date1 = datetime(2024, 1, 1, tzinfo=timezone.utc)
        date2 = datetime(2024, 1, 2, tzinfo=timezone.utc)

        def lignes(cluster_id, points, date_calcul):
            return [
                (
                    "TEST-CAND-PU",
                    2024,
                    clustering["clustering_id"],
                    clustering["version"],
                    cluster_id,
                    f"profil {cluster_id}",
                    "description test",
                    points,
                    date_calcul,
                )
            ]

        upsert_profils(conn, lignes(0, "points v1", date1))
        upsert_profils(conn, lignes(1, "points v2", date2))
        lus = conn.execute(
            text(
                "SELECT cluster_id, points_a_travailler, date_calcul FROM ml.profils_candidats "
                "WHERE candidat_id = 'TEST-CAND-PU' AND annee = 2024"
            )
        ).mappings().all()
        assert len(lus) == 1
        assert lus[0]["cluster_id"] == 1
        assert lus[0]["points_a_travailler"] == "points v2"
        assert lus[0]["date_calcul"] == date2
    finally:
        transaction.rollback()
        conn.close()
