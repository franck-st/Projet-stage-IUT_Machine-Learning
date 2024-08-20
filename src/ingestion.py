import re
from pathlib import Path

import pandas as pd

from src.etl import (
    ErreurQualiteDonnees,
    assurer_schema,
    batch_id,
    echouer_controle,
    executer_values,
    inserer_brut,
    lignes_sql,
    nouveau_controle,
    enregistrer_controle,
    verifier_qualite,
)
from src.generateur_donnees import (
    COLONNES_CANDIDATURES,
    COLONNES_FORMATIONS,
    COLONNES_SESSIONS,
)
from src.nettoyage import lire_export, nettoyer_candidatures, nettoyer_sessions


def _fichiers(repertoire: Path, prefixe: str) -> list[Path]:
    return sorted(
        list(repertoire.glob(f"{prefixe}_*.csv"))
        + list(repertoire.glob(f"{prefixe}_*.xlsx"))
    )


def _annee_fichier(chemin: Path) -> int:
    correspondance = re.search(r"(20\d{2})", chemin.name)
    if not correspondance:
        raise ValueError(f"Année absente du nom de fichier : {chemin.name}")
    return int(correspondance.group(1))


def _absent(conn, repertoire: Path, prefixe: str, dag_id: str, table: str) -> None:
    controle = nouveau_controle(
        "aucun_fichier",
        dag_id,
        table,
        "fichier_absent",
        "bloquant",
        1,
        "echec",
        f"Aucun fichier {prefixe} dans {repertoire}",
    )
    echouer_controle(conn, controle)


def _charger_formation_tx(conn, chemin: Path, annee: int, lot: str, dag_id: str) -> set[str]:
    brut = lire_export(chemin)
    brut["annee"] = str(annee)
    inserer_brut(
        conn,
        brut,
        "brut.formations_brutes",
        ["annee"] + COLONNES_FORMATIONS,
        lot,
        chemin,
    )

    propre = brut.copy()
    propre["annee"] = annee
    numeriques = ["niveau", "places", "coef_maths", "coef_francais", "coef_sciences"]
    for colonne in numeriques:
        propre[colonne] = pd.to_numeric(
            propre[colonne].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
    avant = len(propre)
    propre = propre.drop_duplicates("formation_code")
    doublons = avant - len(propre)

    invalides = (
        propre[["formation_code", "nom", "domaine", "niveau_libelle"] + numeriques]
        .isna()
        .any(axis=1)
        | ~propre["niveau"].isin([1, 3, 4, 5])
        | ~propre["places"].between(55, 95)
    )
    rapport = {
        "lignes_brutes": len(brut),
        "lignes_conservees": int((~invalides).sum()),
        "doublons": int(doublons),
        "lignes_rejetees": int(invalides.sum()),
        "valeurs_manquantes": int(propre.isna().sum().sum()),
        "dates_invalides": 0,
        "notes_invalides": 0,
        "formations_invalides": int(invalides.sum()),
    }
    propre = propre.loc[~invalides].copy()
    verifier_qualite(
        conn,
        propre,
        rapport,
        lot,
        dag_id,
        "nettoye.formations",
        [],
        seuil_rejet=0.0,
    )

    for colonne in ["annee", "niveau", "places"]:
        propre[colonne] = propre[colonne].astype("Int64")
    propre["batch_id"] = lot
    colonnes = [
        "formation_code",
        "annee",
        "nom",
        "domaine",
        "niveau",
        "niveau_libelle",
        "places",
        "coef_maths",
        "coef_francais",
        "coef_sciences",
        "batch_id",
    ]
    sql = """
        INSERT INTO nettoye.formations
            (formation_code, annee, nom, domaine, niveau, niveau_libelle, places,
             coef_maths, coef_francais, coef_sciences, batch_id)
        VALUES %s
        ON CONFLICT (formation_code, annee) DO UPDATE SET
            nom = EXCLUDED.nom,
            domaine = EXCLUDED.domaine,
            niveau = EXCLUDED.niveau,
            niveau_libelle = EXCLUDED.niveau_libelle,
            places = EXCLUDED.places,
            coef_maths = EXCLUDED.coef_maths,
            coef_francais = EXCLUDED.coef_francais,
            coef_sciences = EXCLUDED.coef_sciences,
            batch_id = EXCLUDED.batch_id,
            date_maj = now()
    """
    executer_values(conn, sql, lignes_sql(propre, colonnes))
    return set(propre["formation_code"])


def _upsert_candidats(conn, candidats: pd.DataFrame) -> None:
    colonnes = ["candidat_id", "genre", "region", "diplome_type", "note_bac"]
    sql = """
        INSERT INTO nettoye.candidats (candidat_id, genre, region, diplome_type, note_bac)
        VALUES %s
        ON CONFLICT (candidat_id) DO UPDATE SET
            genre = COALESCE(EXCLUDED.genre, nettoye.candidats.genre),
            region = COALESCE(EXCLUDED.region, nettoye.candidats.region),
            diplome_type = COALESCE(EXCLUDED.diplome_type, nettoye.candidats.diplome_type),
            note_bac = COALESCE(EXCLUDED.note_bac, nettoye.candidats.note_bac),
            date_maj = now()
    """
    executer_values(conn, sql, lignes_sql(candidats, colonnes))


def _upsert_candidatures(conn, candidatures: pd.DataFrame) -> None:
    colonnes = [
        "candidature_id",
        "candidat_id",
        "annee",
        "formation_code",
        "date_candidature",
        "date_concours",
        "note_maths",
        "note_francais",
        "note_sciences",
        "admis",
        "batch_id",
    ]
    sql = """
        INSERT INTO nettoye.candidatures
            (candidature_id, candidat_id, annee, formation_code, date_candidature,
             date_concours, note_maths, note_francais, note_sciences, admis, batch_id)
        VALUES %s
        ON CONFLICT (candidature_id) DO UPDATE SET
            candidat_id = EXCLUDED.candidat_id,
            annee = EXCLUDED.annee,
            formation_code = EXCLUDED.formation_code,
            date_candidature = EXCLUDED.date_candidature,
            date_concours = EXCLUDED.date_concours,
            note_maths = EXCLUDED.note_maths,
            note_francais = EXCLUDED.note_francais,
            note_sciences = EXCLUDED.note_sciences,
            admis = EXCLUDED.admis,
            batch_id = EXCLUDED.batch_id,
            date_maj = now()
    """
    executer_values(conn, sql, lignes_sql(candidatures, colonnes))


def _upsert_sessions(conn, sessions: pd.DataFrame) -> None:
    colonnes = [
        "session_id",
        "candidat_id",
        "annee",
        "date_session",
        "matiere",
        "duree_minutes",
        "score_sur20",
        "termine",
        "batch_id",
    ]
    sql = """
        INSERT INTO nettoye.sessions_entrainement
            (session_id, candidat_id, annee, date_session, matiere,
             duree_minutes, score_sur20, termine, batch_id)
        VALUES %s
        ON CONFLICT (session_id) DO UPDATE SET
            candidat_id = EXCLUDED.candidat_id,
            annee = EXCLUDED.annee,
            date_session = EXCLUDED.date_session,
            matiere = EXCLUDED.matiere,
            duree_minutes = EXCLUDED.duree_minutes,
            score_sur20 = EXCLUDED.score_sur20,
            termine = EXCLUDED.termine,
            batch_id = EXCLUDED.batch_id,
            date_maj = now()
    """
    executer_values(conn, sql, lignes_sql(sessions, colonnes))


def charger_candidatures_tx(conn, repertoire: Path, dag_id: str = "ingestion_candidatures") -> None:
    repertoire = Path(repertoire)
    fichiers = _fichiers(repertoire, "candidatures")
    if not fichiers:
        _absent(conn, repertoire, "candidatures", dag_id, "brut.candidatures_brutes")

    for chemin in fichiers:
        annee = _annee_fichier(chemin)
        lot = batch_id(chemin)
        chemin_formations = repertoire / f"formations_{annee}.csv"
        if not chemin_formations.exists():
            controle = nouveau_controle(
                lot,
                dag_id,
                "brut.formations_brutes",
                "catalogue_absent",
                "bloquant",
                1,
                "echec",
                f"Catalogue absent pour {annee}",
            )
            echouer_controle(conn, controle)
        formations_valides = _charger_formation_tx(
            conn, chemin_formations, annee, batch_id(chemin_formations), dag_id
        )

        brut = lire_export(chemin)
        inserer_brut(
            conn,
            brut,
            "brut.candidatures_brutes",
            COLONNES_CANDIDATURES,
            lot,
            chemin,
        )
        propre, rapport = nettoyer_candidatures(brut, formations_valides)
        verifier_qualite(
            conn,
            propre,
            rapport,
            lot,
            dag_id,
            "nettoye.candidatures",
            ["note_maths", "note_francais", "note_sciences", "note_bac", "date_candidature", "date_concours", "admis"],
        )
        propre["batch_id"] = lot
        candidats = propre[["candidat_id", "genre", "region", "diplome_type", "note_bac"]]
        candidats = candidats.drop_duplicates("candidat_id")
        _upsert_candidats(conn, candidats)
        _upsert_candidatures(conn, propre)
        print(f"{chemin.name} : {len(brut)} brutes, {len(propre)} conservées")


def charger_sessions_tx(conn, repertoire: Path, dag_id: str = "ingestion_entrainements") -> None:
    repertoire = Path(repertoire)
    fichiers = _fichiers(repertoire, "sessions")
    if not fichiers:
        _absent(conn, repertoire, "sessions", dag_id, "brut.entrainements_bruts")

    for chemin in fichiers:
        lot = batch_id(chemin)
        brut = lire_export(chemin)
        inserer_brut(
            conn,
            brut,
            "brut.entrainements_bruts",
            COLONNES_SESSIONS,
            lot,
            chemin,
        )
        propre, rapport = nettoyer_sessions(brut)
        verifier_qualite(
            conn,
            propre,
            rapport,
            lot,
            dag_id,
            "nettoye.sessions_entrainement",
            ["date_session", "duree_minutes", "score_sur20", "termine"],
        )
        propre["batch_id"] = lot
        propre["duree_minutes"] = propre["duree_minutes"].astype("Int64")

        candidats = propre[["candidat_id"]].drop_duplicates().copy()
        for colonne in ["genre", "region", "diplome_type", "note_bac"]:
            candidats[colonne] = None
        _upsert_candidats(conn, candidats)
        _upsert_sessions(conn, propre)
        print(f"{chemin.name} : {len(brut)} brutes, {len(propre)} conservées")


def _executer(engine, operation, repertoire: Path, dag_id: str) -> None:
    assurer_schema(engine)
    try:
        with engine.begin() as conn:
            operation(conn, Path(repertoire), dag_id)
    except ErreurQualiteDonnees as erreur:
        with engine.begin() as conn:
            enregistrer_controle(conn, erreur.controle)
        raise


def charger_candidatures(engine, repertoire: Path) -> None:
    _executer(engine, charger_candidatures_tx, repertoire, "ingestion_candidatures")


def charger_sessions(engine, repertoire: Path) -> None:
    _executer(engine, charger_sessions_tx, repertoire, "ingestion_entrainements")
