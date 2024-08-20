import csv
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.generateur_donnees import COLONNES_CANDIDATURES, COLONNES_SESSIONS, GCE_VERS_NOTE

FORMATS_DATE = ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S")

ALIAS_COLONNES = {
    "id_candidature": "candidature_id",
    "id_candidat": "candidat_id",
    "code_formation": "formation_code",
    "filiere": "formation_code",
    "diplome": "diplome_type",
    "type_diplome": "diplome_type",
    "maths": "note_maths",
    "francais": "note_francais",
    "sciences": "note_sciences",
    "id_session": "session_id",
    "duree": "duree_minutes",
    "score": "score_sur20",
}

TEXTES_CANDIDATURES = ["candidature_id", "candidat_id", "formation_code", "genre", "region", "diplome_type"]
DATES_CANDIDATURES = ["date_candidature", "date_concours"]
NOTES_CANDIDATURES = ["note_maths", "note_francais", "note_sciences"]
REQUIS_CANDIDATURES = ["candidature_id", "candidat_id", "annee", "formation_code"]
REQUIS_SESSIONS = ["session_id", "candidat_id", "annee"]


def _sans_accents(texte) -> str:
    decompose = unicodedata.normalize("NFKD", str(texte))
    return "".join(c for c in decompose if not unicodedata.combining(c))


def _est_vide(valeur) -> bool:
    if valeur is None:
        return True
    if isinstance(valeur, str):
        return not valeur.strip()
    return bool(pd.isna(valeur))


def _nettoyer_texte(valeur):
    if _est_vide(valeur):
        return None
    return str(valeur).strip()


def _nombre(valeur):
    if _est_vide(valeur) or isinstance(valeur, bool):
        return None
    if isinstance(valeur, (int, float, np.integer, np.floating)):
        return float(valeur)
    try:
        return float(str(valeur).strip().replace(",", "."))
    except ValueError:
        return None


def _normaliser_nom_colonne(nom) -> str:
    nom = _sans_accents(nom).replace("\ufeff", "").strip().lower()
    nom = re.sub(r"[\s\-]+", "_", nom)
    return ALIAS_COLONNES.get(nom, nom)


def _preparer_colonnes(brut: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    df = brut.copy()
    df.columns = [_normaliser_nom_colonne(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    for col in colonnes:
        if col not in df.columns:
            df[col] = np.nan
    return df[colonnes]


def _compter_invalides(bruts, parsees) -> int:
    return sum(1 for brut, parse in zip(bruts, parsees) if not _est_vide(brut) and pd.isna(parse))


def _normaliser_annee(valeur):
    nombre = _nombre(valeur)
    if nombre is None or not nombre.is_integer():
        return None
    return int(nombre)


def _normaliser_indicateur(valeur):
    if _est_vide(valeur):
        return None
    if isinstance(valeur, bool):
        return int(valeur)
    if isinstance(valeur, str):
        texte = valeur.strip().lower()
        if texte == "oui":
            return 1
        if texte == "non":
            return 0
    nombre = _nombre(valeur)
    if nombre in (0.0, 1.0):
        return int(nombre)
    return None


def _normaliser_duree(valeur) -> float:
    nombre = _nombre(valeur)
    if nombre is None or not 0 < nombre <= 1440:
        return np.nan
    return nombre


def _normaliser_matiere(valeur):
    if _est_vide(valeur):
        return None
    return _sans_accents(valeur).strip().lower()


def lire_export(chemin: Path) -> pd.DataFrame:
    chemin = Path(chemin)
    # CSV : tout reste du texte ; XLSX : valeurs brutes (une date Excel arrive en Timestamp)
    if chemin.suffix.lower() == ".xlsx":
        return pd.read_excel(chemin, dtype=object)
    with open(chemin, "r", encoding="utf-8-sig", newline="") as fichier:
        extrait = fichier.read(8192)
    try:
        separateur = csv.Sniffer().sniff(extrait, delimiters=",;\t|").delimiter
    except csv.Error:
        separateur = ","
    return pd.read_csv(chemin, encoding="utf-8-sig", sep=separateur, dtype=str)


def normaliser_date(valeur) -> pd.Timestamp:
    if _est_vide(valeur):
        return pd.NaT
    if isinstance(valeur, (pd.Timestamp, datetime, date, np.datetime64)):
        return pd.Timestamp(valeur)
    texte = str(valeur).strip()
    for format_date in FORMATS_DATE:
        try:
            return pd.Timestamp(datetime.strptime(texte, format_date))
        except ValueError:
            continue
    return pd.NaT


def normaliser_note(valeur, diplome_type=None) -> float:
    if _est_vide(valeur) or isinstance(valeur, bool):
        return np.nan
    if isinstance(valeur, (int, float, np.integer, np.floating)):
        note = float(valeur)
    else:
        texte = str(valeur).strip()
        try:
            note = float(texte.replace(",", "."))
        except ValueError:
            lettre = texte.upper()
            diplome = "" if _est_vide(diplome_type) else _sans_accents(diplome_type).lower()
            # une lettre GCE est convertie sauf si le diplome indique autre chose (ex. BAC)
            if lettre in GCE_VERS_NOTE and (not diplome or "gce" in diplome):
                return GCE_VERS_NOTE[lettre]
            return np.nan
    if 0.0 <= note <= 20.0:
        return note
    return np.nan


def nettoyer_candidatures(brut: pd.DataFrame, formations_valides: set[str] | None = None) -> tuple[pd.DataFrame, dict]:
    df = _preparer_colonnes(brut, COLONNES_CANDIDATURES)
    lignes_brutes = len(df)

    for col in TEXTES_CANDIDATURES:
        df[col] = np.array([_nettoyer_texte(v) for v in df[col]], dtype=object)

    doublons = 0
    avant = len(df)
    df = df.drop_duplicates()
    doublons += avant - len(df)
    # les identifiants manquants ne sont pas des doublons entre eux
    masque_doublon = df["candidature_id"].notna() & df.duplicated(subset=["candidature_id"])
    doublons += int(masque_doublon.sum())
    df = df[~masque_doublon]

    dates_invalides = 0
    for col in DATES_CANDIDATURES:
        parsees = [normaliser_date(v) for v in df[col]]
        dates_invalides += _compter_invalides(df[col], parsees)
        df[col] = pd.to_datetime(parsees)

    notes_invalides = 0
    for col in NOTES_CANDIDATURES:
        parsees = [normaliser_note(v) for v in df[col]]
        notes_invalides += _compter_invalides(df[col], parsees)
        df[col] = np.array(parsees, dtype=float)
    parsees = [normaliser_note(v, d) for v, d in zip(df["note_bac"], df["diplome_type"])]
    notes_invalides += _compter_invalides(df["note_bac"], parsees)
    df["note_bac"] = np.array(parsees, dtype=float)

    df["annee"] = pd.array([_normaliser_annee(v) for v in df["annee"]], dtype="Int64")
    df["admis"] = pd.array([_normaliser_indicateur(v) for v in df["admis"]], dtype="Int64")

    masque_rejet = df[REQUIS_CANDIDATURES].isna().any(axis=1)
    rejetees = int(masque_rejet.sum())
    df = df[~masque_rejet]

    formations_invalides = 0
    if formations_valides is not None:
        masque_formation = ~df["formation_code"].isin(formations_valides)
        formations_invalides = int(masque_formation.sum())
        df = df[~masque_formation]
    rejetees += formations_invalides

    df = df.reset_index(drop=True)
    qualite = {
        "lignes_brutes": int(lignes_brutes),
        "lignes_conservees": int(len(df)),
        "doublons": int(doublons),
        "lignes_rejetees": int(rejetees),
        "valeurs_manquantes": int(df.isna().sum().sum()),
        "dates_invalides": int(dates_invalides),
        "notes_invalides": int(notes_invalides),
        "formations_invalides": int(formations_invalides),
    }
    return df, qualite


def nettoyer_sessions(brut: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = _preparer_colonnes(brut, COLONNES_SESSIONS)
    lignes_brutes = len(df)

    for col in ["session_id", "candidat_id"]:
        df[col] = np.array([_nettoyer_texte(v) for v in df[col]], dtype=object)
    df["matiere"] = np.array([_normaliser_matiere(v) for v in df["matiere"]], dtype=object)

    doublons = 0
    avant = len(df)
    df = df.drop_duplicates()
    doublons += avant - len(df)
    masque_doublon = df["session_id"].notna() & df.duplicated(subset=["session_id"])
    doublons += int(masque_doublon.sum())
    df = df[~masque_doublon]

    parsees = [normaliser_date(v) for v in df["date_session"]]
    dates_invalides = _compter_invalides(df["date_session"], parsees)
    df["date_session"] = pd.to_datetime(parsees)

    df["annee"] = pd.array([_normaliser_annee(v) for v in df["annee"]], dtype="Int64")

    parsees = [_normaliser_duree(v) for v in df["duree_minutes"]]
    durees_invalides = _compter_invalides(df["duree_minutes"], parsees)
    df["duree_minutes"] = np.array(parsees, dtype=float)

    parsees = [normaliser_note(v) for v in df["score_sur20"]]
    notes_invalides = _compter_invalides(df["score_sur20"], parsees)
    df["score_sur20"] = np.array(parsees, dtype=float)

    df["termine"] = pd.array([_normaliser_indicateur(v) for v in df["termine"]], dtype="Int64")

    masque_rejet = df[REQUIS_SESSIONS].isna().any(axis=1)
    rejetees = int(masque_rejet.sum())
    df = df[~masque_rejet].reset_index(drop=True)

    qualite = {
        "lignes_brutes": int(lignes_brutes),
        "lignes_conservees": int(len(df)),
        "doublons": int(doublons),
        "lignes_rejetees": int(rejetees),
        "valeurs_manquantes": int(df.isna().sum().sum()),
        "dates_invalides": int(dates_invalides),
        "notes_invalides": int(notes_invalides),
        "durees_invalides": int(durees_invalides),
    }
    return df, qualite
