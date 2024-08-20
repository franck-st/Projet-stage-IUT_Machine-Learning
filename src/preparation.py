from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.etl import executer_values, lignes_sql

ANNEES = [2019, 2020, 2021, 2022, 2023, 2024]
PARTITIONS = {"train": (2019, 2022), "validation": (2023, 2023), "test": (2024, 2024)}

CIBLE_ADMISSION = "admis"
# Colonnes conservées pour les jointures et les contrôles, jamais pour le modèle.
METADONNEES_ADMISSION = [
    "candidature_id",
    "candidat_id",
    "formation_code",
    "annee",
    "partition",
    "date_concours",
    "genre",
    "region",
]
FEATURES_ADMISSION = [
    "note_maths",
    "note_francais",
    "note_sciences",
    "note_bac",
    "diplome_type",
    "domaine",
    "niveau",
    "places",
    "coef_maths",
    "coef_francais",
    "coef_sciences",
    "nb_sessions_terminees",
    "moyenne_scores",
    "duree_totale_minutes",
]
FEATURES_PROFIL = [
    "note_bac",
    "note_maths",
    "note_francais",
    "note_sciences",
    "nb_sessions_terminees",
    "moyenne_scores",
    "duree_totale_minutes",
]

COLONNES_ADMISSION = [
    "candidature_id",
    "candidat_id",
    "annee",
    "partition",
    "formation_code",
    "date_concours",
    "genre",
    "region",
    "diplome_type",
    "note_bac",
    "note_maths",
    "note_francais",
    "note_sciences",
    "domaine",
    "niveau",
    "places",
    "coef_maths",
    "coef_francais",
    "coef_sciences",
    "nb_sessions_terminees",
    "moyenne_scores",
    "duree_totale_minutes",
    "admis",
]
COLONNES_PROFIL = [
    "candidat_id",
    "annee",
    "partition",
    "note_bac",
    "note_maths",
    "note_francais",
    "note_sciences",
    "nb_sessions_terminees",
    "moyenne_scores",
    "duree_totale_minutes",
]

SQL_INSERT_ADMISSION = (
    f"INSERT INTO pret_analyse.dataset_admission ({', '.join(COLONNES_ADMISSION)}) VALUES %s"
)
SQL_INSERT_PROFIL = (
    f"INSERT INTO pret_analyse.dataset_profil ({', '.join(COLONNES_PROFIL)}) VALUES %s"
)


def partition_de(annee: int) -> str:
    for nom, (debut, fin) in PARTITIONS.items():
        if debut <= annee <= fin:
            return nom
    raise ValueError(f"Année hors du découpage temporel : {annee}")


def assurer_tables_datasets(engine) -> None:
    chemin = Path(__file__).resolve().parents[1] / "sql" / "002_datasets.sql"
    script = chemin.read_text(encoding="utf-8")
    with engine.begin() as conn:
        for instruction in script.split(";"):
            if instruction.strip():
                conn.exec_driver_sql(instruction)


def lire_candidatures_annee(conn, annee: int) -> pd.DataFrame:
    df = pd.read_sql(
        text(
            """
            SELECT c.candidature_id, c.candidat_id, c.annee, c.formation_code,
                   c.date_concours, c.note_maths, c.note_francais, c.note_sciences,
                   c.admis, ca.genre, ca.region, ca.diplome_type, ca.note_bac
            FROM nettoye.candidatures c
            JOIN nettoye.candidats ca ON ca.candidat_id = c.candidat_id
            WHERE c.annee = :annee
            """
        ),
        conn,
        params={"annee": annee},
    )
    # Avec SQLAlchemy 1.4, pandas garde les types Python (date, Decimal) : on convertit.
    df["annee"] = pd.to_numeric(df["annee"]).astype("int64")
    df["date_concours"] = pd.to_datetime(df["date_concours"])
    for colonne in ["note_maths", "note_francais", "note_sciences", "note_bac", "admis"]:
        df[colonne] = pd.to_numeric(df[colonne])
    return df


def lire_formations_annee(conn, annee: int) -> pd.DataFrame:
    df = pd.read_sql(
        text(
            """
            SELECT formation_code, annee, domaine, niveau, places,
                   coef_maths, coef_francais, coef_sciences
            FROM nettoye.formations
            WHERE annee = :annee
            """
        ),
        conn,
        params={"annee": annee},
    )
    df["annee"] = pd.to_numeric(df["annee"]).astype("int64")
    for colonne in ["niveau", "places", "coef_maths", "coef_francais", "coef_sciences"]:
        df[colonne] = pd.to_numeric(df[colonne])
    return df


def lire_sessions_candidats(conn, annee: int) -> pd.DataFrame:
    # Toutes les sessions des candidats de l'année, y compris celles des années
    # précédentes : le filtre se fait sur la date du concours, pas sur l'année.
    df = pd.read_sql(
        text(
            """
            SELECT s.session_id, s.candidat_id, s.date_session,
                   s.duree_minutes, s.score_sur20, s.termine
            FROM nettoye.sessions_entrainement s
            WHERE s.candidat_id IN (
                SELECT candidat_id FROM nettoye.candidatures WHERE annee = :annee
            )
            """
        ),
        conn,
        params={"annee": annee},
    )
    df["date_session"] = pd.to_datetime(df["date_session"])
    for colonne in ["duree_minutes", "score_sur20", "termine"]:
        df[colonne] = pd.to_numeric(df[colonne])
    return df


def agreger_sessions(references: pd.DataFrame, sessions: pd.DataFrame, cle: list[str]) -> pd.DataFrame:
    # references : une ligne par clé, avec candidat_id et date_concours.
    # Seules les sessions terminées et strictement antérieures au concours comptent.
    # Une session sans score est comptée dans nb_sessions_terminees mais ignorée
    # dans moyenne_scores, qui reste nulle s'il n'y a aucun score exploitable.
    colonnes = list(dict.fromkeys(cle + ["candidat_id", "date_concours"]))
    joint = references[colonnes].merge(sessions, on="candidat_id", how="left")
    masque = (
        (joint["termine"] == 1)
        & joint["date_session"].notna()
        & joint["date_concours"].notna()
        & (joint["date_session"] < joint["date_concours"])
    )
    agg = (
        joint.loc[masque]
        .groupby(cle)
        .agg(
            nb_sessions_terminees=("session_id", "count"),
            moyenne_scores=("score_sur20", "mean"),
            duree_totale_minutes=("duree_minutes", "sum"),
        )
        .reset_index()
    )
    resultat = references[cle].merge(agg, on=cle, how="left")
    resultat["nb_sessions_terminees"] = resultat["nb_sessions_terminees"].fillna(0)
    resultat["duree_totale_minutes"] = resultat["duree_totale_minutes"].fillna(0)
    return resultat


def construire_admission(candidatures: pd.DataFrame, formations: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    df = candidatures.merge(
        formations, on=["formation_code", "annee"], how="left", validate="m:1"
    )
    stats = agreger_sessions(
        df[["candidature_id", "candidat_id", "date_concours"]],
        sessions,
        ["candidature_id"],
    )
    df = df.merge(stats, on="candidature_id", how="left", validate="1:1")
    df["partition"] = df["annee"].map(partition_de)
    return df


def construire_profil(candidatures: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    # Une ligne par candidat et par année. Si un candidat a plusieurs candidatures
    # la même année, les notes sont moyennées et la date de concours la plus
    # tardive sert de référence pour les sessions.
    references = candidatures.groupby(["candidat_id", "annee"], as_index=False).agg(
        date_concours=("date_concours", "max"),
        note_bac=("note_bac", "mean"),
        note_maths=("note_maths", "mean"),
        note_francais=("note_francais", "mean"),
        note_sciences=("note_sciences", "mean"),
    )
    stats = agreger_sessions(references, sessions, ["candidat_id", "annee"])
    profil = references.merge(stats, on=["candidat_id", "annee"], how="left", validate="1:1")
    profil["partition"] = profil["annee"].map(partition_de)
    return profil


def preparer_annee(conn, annee: int) -> dict:
    candidatures = lire_candidatures_annee(conn, annee)
    formations = lire_formations_annee(conn, annee)
    sessions = lire_sessions_candidats(conn, annee)

    admission = construire_admission(candidatures, formations, sessions)
    profil = construire_profil(candidatures, sessions)

    for colonne in ["annee", "niveau", "places", "nb_sessions_terminees", "duree_totale_minutes", "admis"]:
        admission[colonne] = admission[colonne].astype("Int64")
    for colonne in ["annee", "nb_sessions_terminees", "duree_totale_minutes"]:
        profil[colonne] = profil[colonne].astype("Int64")

    # Reconstruction de l'année : suppression puis réinsertion dans la même
    # transaction. Un rerun ne duplique rien, une erreur annule tout le lot.
    conn.execute(
        text("DELETE FROM pret_analyse.dataset_admission WHERE annee = :annee"),
        {"annee": annee},
    )
    conn.execute(
        text("DELETE FROM pret_analyse.dataset_profil WHERE annee = :annee"),
        {"annee": annee},
    )
    executer_values(conn, SQL_INSERT_ADMISSION, lignes_sql(admission, COLONNES_ADMISSION))
    executer_values(conn, SQL_INSERT_PROFIL, lignes_sql(profil, COLONNES_PROFIL))
    return {"annee": annee, "admission": len(admission), "profil": len(profil)}


def preparer_datasets(engine, annees: list[int] | None = None) -> list[dict]:
    assurer_tables_datasets(engine)
    resultats = []
    for annee in ANNEES if annees is None else annees:
        # Chaque année a sa propre transaction : une année en erreur n'annule
        # pas les années déjà reconstruites.
        with engine.begin() as conn:
            resultat = preparer_annee(conn, annee)
        resultats.append(resultat)
        print(f"{annee} : {resultat['admission']} lignes admission, {resultat['profil']} lignes profil")
    return resultats
