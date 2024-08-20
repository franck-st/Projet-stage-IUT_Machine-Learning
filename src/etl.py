import hashlib
import json
import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from psycopg2.extras import execute_values
from sqlalchemy import create_engine, text


class ErreurQualiteDonnees(RuntimeError):
    def __init__(self, controle):
        self.controle = controle
        super().__init__(controle["details"])


def moteur_projet():
    return create_engine(os.environ["PROJECT_DATABASE_URL"], pool_pre_ping=True)


def assurer_schema(engine) -> None:
    chemin = Path(__file__).resolve().parents[1] / "sql" / "001_etl.sql"
    script = chemin.read_text(encoding="utf-8")
    with engine.begin() as conn:
        for instruction in script.split(";"):
            if instruction.strip():
                conn.exec_driver_sql(instruction)


def valeur_sql(valeur):
    if valeur is None:
        return None
    try:
        if pd.isna(valeur):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(valeur, (pd.Timestamp, datetime)):
        return valeur.strftime("%Y-%m-%d")
    if isinstance(valeur, date):
        return valeur.isoformat()
    if hasattr(valeur, "item"):
        return valeur.item()
    return valeur


def lignes_sql(df: pd.DataFrame, colonnes: list[str]) -> list[tuple]:
    return [
        tuple(valeur_sql(valeur) for valeur in ligne)
        for ligne in df[colonnes].itertuples(index=False, name=None)
    ]


def executer_values(conn, sql: str, lignes: list[tuple]) -> None:
    if not lignes:
        return
    with conn.connection.cursor() as cursor:
        execute_values(cursor, sql, lignes, page_size=1000)


def batch_id(chemin: Path) -> str:
    empreinte = hashlib.sha256()
    with chemin.open("rb") as fichier:
        for bloc in iter(lambda: fichier.read(1024 * 1024), b""):
            empreinte.update(bloc)
    return empreinte.hexdigest()


def hash_ligne(ligne: tuple) -> str:
    texte = "\x1f".join("" if pd.isna(valeur) else str(valeur) for valeur in ligne)
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()


def inserer_brut(conn, df: pd.DataFrame, table: str, colonnes: list[str], lot: str, source: Path) -> None:
    lignes = []
    for numero, ligne in enumerate(df[colonnes].itertuples(index=False, name=None), start=1):
        lignes.append(
            (lot, numero, hash_ligne(ligne), source.name)
            + tuple(valeur_sql(valeur) for valeur in ligne)
        )
    noms = ", ".join(["batch_id", "ligne_numero", "ligne_hash", "fichier_source"] + colonnes)
    sql = f"""
        INSERT INTO {table} ({noms}) VALUES %s
        ON CONFLICT (batch_id, ligne_numero) DO NOTHING
    """
    executer_values(conn, sql, lignes)


def nouveau_controle(lot, dag_id, table, regle, gravite, anomalies, statut, details):
    return {
        "batch_id": lot,
        "dag_id": dag_id,
        "table_cible": table,
        "regle": regle,
        "gravite": gravite,
        "nb_anomalies": int(anomalies),
        "statut": statut,
        "details": details,
    }


def enregistrer_controle(conn, controle: dict) -> None:
    conn.execute(
        text(
            """
            INSERT INTO qualite.controles
                (batch_id, dag_id, table_cible, regle, gravite, nb_anomalies, statut, details)
            VALUES
                (:batch_id, :dag_id, :table_cible, :regle, :gravite, :nb_anomalies, :statut, :details)
            """
        ),
        controle,
    )


def echouer_controle(conn, controle: dict) -> None:
    enregistrer_controle(conn, controle)
    raise ErreurQualiteDonnees(controle)


def verifier_qualite(
    conn,
    df: pd.DataFrame,
    rapport: dict,
    lot: str,
    dag_id: str,
    table: str,
    colonnes_critiques: list[str],
    seuil_rejet: float = 0.05,
) -> None:
    total = rapport["lignes_brutes"]
    if total == 0:
        controle = nouveau_controle(
            lot, dag_id, table, "fichier_vide", "bloquant", 1, "echec", "Le fichier ne contient aucune ligne."
        )
        echouer_controle(conn, controle)

    ratio = lambda cle: rapport.get(cle, 0) / total
    problemes = []
    if rapport["lignes_conservees"] == 0:
        problemes.append(("aucune_ligne_conservee", total))
    if ratio("lignes_rejetees") > seuil_rejet:
        problemes.append(("trop_de_lignes_rejetees", rapport["lignes_rejetees"]))
    if ratio("formations_invalides") > 0.01:
        problemes.append(("formations_inconnues", rapport["formations_invalides"]))
    if ratio("notes_invalides") > 0.05:
        problemes.append(("notes_invalides", rapport["notes_invalides"]))
    if ratio("dates_invalides") > 0.05:
        problemes.append(("dates_invalides", rapport["dates_invalides"]))
    if ratio("durees_invalides") > 0.05:
        problemes.append(("durees_invalides", rapport["durees_invalides"]))
    for colonne in colonnes_critiques:
        if colonne in df and df[colonne].isna().mean() > 0.5:
            problemes.append((f"colonne_surtout_vide_{colonne}", int(df[colonne].isna().sum())))

    if problemes:
        regle, anomalies = problemes[0]
        controle = nouveau_controle(
            lot,
            dag_id,
            table,
            regle,
            "bloquant",
            anomalies,
            "echec",
            json.dumps(rapport, ensure_ascii=False),
        )
        echouer_controle(conn, controle)

    anomalies = sum(
        rapport.get(cle, 0)
        for cle in (
            "doublons",
            "lignes_rejetees",
            "valeurs_manquantes",
            "dates_invalides",
            "notes_invalides",
            "formations_invalides",
            "durees_invalides",
        )
    )
    statut = "avertissement" if anomalies else "ok"
    controle = nouveau_controle(
        lot,
        dag_id,
        table,
        "controles_generaux",
        "avertissement" if anomalies else "info",
        anomalies,
        statut,
        json.dumps(rapport, ensure_ascii=False),
    )
    enregistrer_controle(conn, controle)
