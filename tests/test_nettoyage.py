from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.generateur_donnees import COLONNES_CANDIDATURES, COLONNES_SESSIONS, generer_donnees
from src.nettoyage import (
    lire_export,
    nettoyer_candidatures,
    nettoyer_sessions,
    normaliser_date,
    normaliser_note,
)

GRAINE = 7
ANNEE = 2021
VOLUME = 200


@pytest.fixture(scope="module")
def jeu_csv(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("nettoyage_csv")
    generer_donnees([ANNEE], VOLUME, GRAINE, dossier, "csv")
    return dossier


@pytest.fixture(scope="module")
def jeu_xlsx(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("nettoyage_xlsx")
    generer_donnees([ANNEE], VOLUME, GRAINE, dossier, "xlsx")
    return dossier


def ligne_candidature(**remplacements):
    ligne = {
        "candidature_id": "C1",
        "candidat_id": "CAND1",
        "annee": "2021",
        "formation_code": "GI-N1",
        "date_candidature": "2021-03-01",
        "date_concours": "2021-07-05",
        "genre": "M",
        "region": "Centre",
        "diplome_type": "BAC",
        "note_bac": "12.0",
        "note_maths": "10.0",
        "note_francais": "11.0",
        "note_sciences": "9.0",
        "admis": "1",
    }
    ligne.update(remplacements)
    return ligne


def ligne_session(**remplacements):
    ligne = {
        "session_id": "S1",
        "candidat_id": "CAND1",
        "annee": "2021",
        "date_session": "2021-06-01",
        "matiere": "maths",
        "duree_minutes": "60",
        "score_sur20": "10.0",
        "termine": "1",
    }
    ligne.update(remplacements)
    return ligne


def verifier_candidatures_propres(df, qualite, lignes_brutes):
    assert list(df.columns) == COLONNES_CANDIDATURES
    assert str(df["annee"].dtype) == "Int64"
    assert str(df["admis"].dtype) == "Int64"
    assert str(df["date_candidature"].dtype) == "datetime64[ns]"
    assert str(df["date_concours"].dtype) == "datetime64[ns]"
    for col in ["note_bac", "note_maths", "note_francais", "note_sciences"]:
        assert df[col].dtype == np.float64
    assert df["candidature_id"].is_unique
    assert qualite["lignes_brutes"] == lignes_brutes
    assert qualite["lignes_conservees"] == len(df)
    assert qualite["lignes_brutes"] == qualite["lignes_conservees"] + qualite["doublons"] + qualite["lignes_rejetees"]


def verifier_sessions_propres(df, qualite, lignes_brutes):
    assert list(df.columns) == COLONNES_SESSIONS
    assert str(df["annee"].dtype) == "Int64"
    assert str(df["termine"].dtype) == "Int64"
    assert str(df["date_session"].dtype) == "datetime64[ns]"
    assert df["duree_minutes"].dtype == np.float64
    assert df["score_sur20"].dtype == np.float64
    assert df["session_id"].is_unique
    assert qualite["lignes_brutes"] == lignes_brutes
    assert qualite["lignes_conservees"] == len(df)
    assert qualite["lignes_brutes"] == qualite["lignes_conservees"] + qualite["doublons"] + qualite["lignes_rejetees"]


def test_lire_export_csv_valeurs_en_texte(jeu_csv):
    brut = lire_export(jeu_csv / f"candidatures_{ANNEE}.csv")
    assert list(brut.columns) == COLONNES_CANDIDATURES
    assert all(str(dtype) == "object" for dtype in brut.dtypes)
    assert isinstance(brut["annee"].dropna().iloc[0], str)
    assert isinstance(brut["note_maths"].dropna().iloc[0], str)
    assert len(brut) > VOLUME


def test_lire_export_xlsx(jeu_xlsx):
    brut = lire_export(jeu_xlsx / f"candidatures_{ANNEE}.xlsx")
    assert list(brut.columns) == COLONNES_CANDIDATURES
    assert len(brut) > VOLUME
    sessions = lire_export(jeu_xlsx / f"sessions_{ANNEE}.xlsx")
    assert list(sessions.columns) == COLONNES_SESSIONS
    assert len(sessions) > 0


def test_lire_export_separateur_point_virgule_et_bom(tmp_path):
    chemin = tmp_path / "export.csv"
    chemin.write_text("id;note\r\n1;12,5\r\n2;13.5\r\n", encoding="utf-8-sig")
    brut = lire_export(chemin)
    assert list(brut.columns) == ["id", "note"]
    assert list(brut["note"]) == ["12,5", "13.5"]


def test_normaliser_date_formats():
    attendu = pd.Timestamp(2021, 7, 5)
    assert normaliser_date("2021-07-05") == attendu
    assert normaliser_date("05/07/2021") == attendu
    assert normaliser_date("2021/07/05") == attendu
    assert normaliser_date(" 05/07/2021 ") == attendu
    assert normaliser_date(pd.Timestamp(2021, 7, 5)) == attendu
    assert normaliser_date(datetime(2021, 7, 5)) == attendu
    # JJ/MM/AAAA : le jour d'abord, pas le mois
    assert normaliser_date("07/05/2021") == pd.Timestamp(2021, 5, 7)


def test_normaliser_date_manquantes_et_invalides():
    for valeur in [None, "", "   ", np.nan, pd.NaT]:
        assert pd.isna(normaliser_date(valeur))
    for valeur in ["32/01/2021", "2021-13-01", "2021-02-30", "31/02/2021", "abc", "15/2021", "20210705"]:
        assert pd.isna(normaliser_date(valeur)), valeur


def test_normaliser_note_nombres():
    assert normaliser_note("15.5") == 15.5
    assert normaliser_note("15,5") == 15.5
    assert normaliser_note(" 12,25 ") == 12.25
    assert normaliser_note(15) == 15.0
    assert normaliser_note("15") == 15.0
    assert normaliser_note(0) == 0.0
    assert normaliser_note("20") == 20.0


def test_normaliser_note_gce():
    assert normaliser_note("A", "GCE_A_LEVEL") == 17.0
    assert normaliser_note("b", "gce a level") == 15.0
    assert normaliser_note("C", "GCE") == 13.0
    assert normaliser_note("D") == 11.0
    assert normaliser_note("E", "GCE_A_LEVEL") == 9.0
    # une lettre avec un diplome chiffre est incoherente
    assert pd.isna(normaliser_note("A", "BAC"))
    assert pd.isna(normaliser_note("F", "GCE_A_LEVEL"))


def test_normaliser_note_invalides():
    for valeur in ["25", "-2", 25, -2, "abc", "", None, np.nan, "20,5,1"]:
        assert pd.isna(normaliser_note(valeur)), valeur


def test_alias_et_accents_de_colonnes():
    brut = pd.DataFrame({
        "ID Candidature": ["C1"],
        "ID Candidat": ["CAND1"],
        "Année": ["2021"],
        "Filière": ["GI-N1"],
        "Date Candidature": ["01/03/2021"],
        "Date Concours": ["2021/07/05"],
        "Genre": ["M"],
        "Région": ["Centre"],
        "Diplôme": ["GCE_A_LEVEL"],
        "Note Bac": ["B"],
        "Maths": ["12,5"],
        "Français": ["14.0"],
        "Sciences": ["10"],
        "Admis": ["oui"],
    })
    df, qualite = nettoyer_candidatures(brut)
    assert list(df.columns) == COLONNES_CANDIDATURES
    ligne = df.iloc[0]
    assert ligne["candidature_id"] == "C1"
    assert ligne["candidat_id"] == "CAND1"
    assert ligne["formation_code"] == "GI-N1"
    assert ligne["annee"] == 2021
    assert ligne["date_candidature"] == pd.Timestamp(2021, 3, 1)
    assert ligne["date_concours"] == pd.Timestamp(2021, 7, 5)
    assert ligne["note_bac"] == 15.0
    assert ligne["note_maths"] == 12.5
    assert ligne["note_francais"] == 14.0
    assert ligne["note_sciences"] == 10.0
    assert ligne["admis"] == 1
    assert qualite["lignes_conservees"] == 1
    assert qualite["notes_invalides"] == 0
    assert qualite["dates_invalides"] == 0


def test_alias_colonnes_sessions():
    brut = pd.DataFrame({
        "ID Session": ["S1"],
        "ID Candidat": ["CAND1"],
        "Année": [2021],
        "Date Session": ["05/07/2021"],
        "Matière": ["Français"],
        "Durée": ["90"],
        "Score": ["11,5"],
        "Terminé": ["non"],
    })
    df, qualite = nettoyer_sessions(brut)
    assert list(df.columns) == COLONNES_SESSIONS
    ligne = df.iloc[0]
    assert ligne["session_id"] == "S1"
    assert ligne["matiere"] == "francais"
    assert ligne["duree_minutes"] == 90.0
    assert ligne["score_sur20"] == 11.5
    assert ligne["termine"] == 0
    assert qualite["lignes_conservees"] == 1


def test_doublons_exactes_puis_identifiants():
    brut = pd.DataFrame([
        ligne_candidature(),
        ligne_candidature(),
        ligne_candidature(genre="F"),
        ligne_candidature(candidature_id="C2", candidat_id="CAND2"),
    ])
    df, qualite = nettoyer_candidatures(brut)
    assert qualite["lignes_brutes"] == 4
    assert qualite["doublons"] == 2
    assert qualite["lignes_conservees"] == 2
    assert list(df["candidature_id"]) == ["C1", "C2"]
    # la premiere occurrence est conservee
    assert list(df["genre"]) == ["M", "M"]


def test_identifiants_manquants_ne_sont_pas_des_doublons():
    brut = pd.DataFrame([
        ligne_candidature(candidature_id=None),
        ligne_candidature(candidature_id=None, candidat_id="CAND9"),
        ligne_candidature(candidature_id="C3", candidat_id="CAND3"),
    ])
    df, qualite = nettoyer_candidatures(brut)
    assert qualite["doublons"] == 0
    assert qualite["lignes_rejetees"] == 2
    assert qualite["lignes_conservees"] == 1


def test_notes_invalides_comptees_et_mises_a_nan():
    brut = pd.DataFrame([
        ligne_candidature(candidature_id="C1", note_maths="25"),
        ligne_candidature(candidature_id="C2", note_maths="-2"),
        ligne_candidature(candidature_id="C3", note_maths="abc"),
        ligne_candidature(candidature_id="C4", note_maths="12,5"),
        ligne_candidature(candidature_id="C5", note_maths=None),
    ])
    df, qualite = nettoyer_candidatures(brut)
    assert qualite["notes_invalides"] == 3
    assert df["note_maths"].isna().sum() == 4
    assert df.loc[df["candidature_id"] == "C4", "note_maths"].iloc[0] == 12.5
    # jamais de plafonnement : 25 ne devient pas 20
    assert df["note_maths"].dropna().max() == 12.5


def test_conversion_gce_et_virgule_dans_le_pipeline():
    brut = pd.DataFrame([
        ligne_candidature(candidature_id="C1", diplome_type="GCE_A_LEVEL", note_bac="A"),
        ligne_candidature(candidature_id="C2", diplome_type="GCE_A_LEVEL", note_bac="e"),
        ligne_candidature(candidature_id="C3", diplome_type="BAC", note_bac="14,5"),
    ])
    df, qualite = nettoyer_candidatures(brut)
    assert list(df["note_bac"]) == [17.0, 9.0, 14.5]
    assert qualite["notes_invalides"] == 0


def test_dates_multi_formats_et_invalides_comptees():
    brut = pd.DataFrame([
        ligne_candidature(candidature_id="C1", date_candidature="2021-03-01", date_concours="05/07/2021"),
        ligne_candidature(candidature_id="C2", date_candidature="01/03/2021", date_concours="2021/07/05"),
        ligne_candidature(candidature_id="C3", date_candidature="31/02/2021", date_concours="pas une date"),
        ligne_candidature(candidature_id="C4", date_candidature=None, date_concours="2021-07-05"),
    ])
    df, qualite = nettoyer_candidatures(brut)
    assert qualite["dates_invalides"] == 2
    assert df["date_candidature"].isna().sum() == 2
    assert df.loc[df["candidature_id"] == "C1", "date_concours"].iloc[0] == pd.Timestamp(2021, 7, 5)
    assert df.loc[df["candidature_id"] == "C2", "date_candidature"].iloc[0] == pd.Timestamp(2021, 3, 1)
    assert df.loc[df["candidature_id"] == "C2", "date_concours"].iloc[0] == pd.Timestamp(2021, 7, 5)


def test_identifiants_requis_manquants_rejetes():
    brut = pd.DataFrame([
        ligne_candidature(candidature_id=""),
        ligne_candidature(candidature_id="C2", candidat_id="  "),
        ligne_candidature(candidature_id="C3", annee="abc"),
        ligne_candidature(candidature_id="C4", formation_code=None),
        ligne_candidature(candidature_id="C5"),
    ])
    df, qualite = nettoyer_candidatures(brut)
    assert qualite["lignes_rejetees"] == 4
    assert qualite["lignes_conservees"] == 1
    assert list(df["candidature_id"]) == ["C5"]
    assert qualite["lignes_brutes"] == qualite["lignes_conservees"] + qualite["doublons"] + qualite["lignes_rejetees"]


def test_formation_inconnue_rejetees_et_comptees():
    brut = pd.DataFrame([
        ligne_candidature(candidature_id="C1", formation_code="GI-N1"),
        ligne_candidature(candidature_id="C2", formation_code="XX-N9"),
        ligne_candidature(candidature_id="C3", formation_code="GEII-N3"),
    ])
    df, qualite = nettoyer_candidatures(brut, {"GI-N1", "GEII-N3"})
    assert qualite["formations_invalides"] == 1
    assert qualite["lignes_rejetees"] == 1
    assert list(df["candidature_id"]) == ["C1", "C3"]
    # sans liste de formations valides, aucun rejet pour ce motif
    df2, qualite2 = nettoyer_candidatures(brut)
    assert qualite2["formations_invalides"] == 0
    assert qualite2["lignes_rejetees"] == 0
    assert len(df2) == 3


def test_sessions_termine_et_duree_invalide():
    brut = pd.DataFrame([
        ligne_session(session_id="S1", termine="oui", duree_minutes="90"),
        ligne_session(session_id="S2", termine="non", score_sur20=None),
        ligne_session(session_id="S3", termine="0", duree_minutes="-5"),
        ligne_session(session_id="S4", termine="1", duree_minutes="0"),
        ligne_session(session_id="S5", termine="1", duree_minutes="1441"),
        ligne_session(session_id="S6", termine="peut-etre", duree_minutes="abc"),
        ligne_session(session_id="S7", termine="1", duree_minutes=None),
        ligne_session(session_id="S8", termine="1", duree_minutes="1440"),
    ])
    df, qualite = nettoyer_sessions(brut)
    assert qualite["lignes_conservees"] == 8
    assert df["termine"].iloc[0] == 1
    assert df["termine"].iloc[1] == 0
    assert df["termine"].iloc[2] == 0
    assert pd.isna(df["termine"].iloc[5])
    assert qualite["durees_invalides"] == 4
    assert df["duree_minutes"].isna().sum() == 5
    assert df["duree_minutes"].iloc[0] == 90.0
    assert df["duree_minutes"].iloc[7] == 1440.0
    # session non terminee : pas de score invente
    assert pd.isna(df["score_sur20"].iloc[1])


def test_sessions_identifiants_requis_et_doublons():
    brut = pd.DataFrame([
        ligne_session(session_id="S1"),
        ligne_session(session_id="S1", matiere="francais"),
        ligne_session(session_id=None),
        ligne_session(session_id="S4", candidat_id=None),
        ligne_session(session_id="S5", annee=""),
    ])
    df, qualite = nettoyer_sessions(brut)
    assert qualite["doublons"] == 1
    assert qualite["lignes_rejetees"] == 3
    assert qualite["lignes_conservees"] == 1
    assert list(df["session_id"]) == ["S1"]
    assert df["matiere"].iloc[0] == "maths"


def test_nettoyer_candidatures_jeu_csv(jeu_csv):
    brut = lire_export(jeu_csv / f"candidatures_{ANNEE}.csv")
    df, qualite = nettoyer_candidatures(brut)
    verifier_candidatures_propres(df, qualite, len(brut))
    assert qualite["doublons"] > 0
    assert qualite["lignes_rejetees"] == 0
    assert qualite["valeurs_manquantes"] > 0
    assert df["date_concours"].notna().all()
    for col in ["note_bac", "note_maths", "note_francais", "note_sciences"]:
        assert df[col].dropna().between(0, 20).all()
    assert set(df["admis"].dropna().unique()) <= {0, 1}


def test_nettoyer_candidatures_jeu_xlsx(jeu_xlsx):
    brut = lire_export(jeu_xlsx / f"candidatures_{ANNEE}.xlsx")
    df, qualite = nettoyer_candidatures(brut)
    verifier_candidatures_propres(df, qualite, len(brut))
    assert qualite["doublons"] > 0


def test_nettoyer_sessions_jeu_csv(jeu_csv):
    brut = lire_export(jeu_csv / f"sessions_{ANNEE}.csv")
    df, qualite = nettoyer_sessions(brut)
    verifier_sessions_propres(df, qualite, len(brut))
    assert qualite["doublons"] > 0
    assert set(df["matiere"].dropna().unique()) <= {"maths", "francais", "sciences"}
    durees = df["duree_minutes"].dropna()
    assert ((durees > 0) & (durees <= 1440)).all()
    assert df["score_sur20"].dropna().between(0, 20).all()
    assert set(df["termine"].dropna().unique()) <= {0, 1}
    non_termines = df[df["termine"] == 0]
    assert len(non_termines) > 0
    assert non_termines["score_sur20"].isna().all()


def test_nettoyer_sessions_jeu_xlsx(jeu_xlsx):
    brut = lire_export(jeu_xlsx / f"sessions_{ANNEE}.xlsx")
    df, qualite = nettoyer_sessions(brut)
    verifier_sessions_propres(df, qualite, len(brut))
    assert qualite["doublons"] > 0


def test_formations_valides_du_catalogue(jeu_csv):
    brut = lire_export(jeu_csv / f"candidatures_{ANNEE}.csv")
    catalogue = pd.read_csv(jeu_csv / f"formations_{ANNEE}.csv")
    valides = set(catalogue["formation_code"])
    df, qualite = nettoyer_candidatures(brut, valides)
    assert qualite["formations_invalides"] == 0
    assert set(df["formation_code"]) <= valides
    df_sans, _ = nettoyer_candidatures(brut)
    pd.testing.assert_frame_equal(df, df_sans)


def test_meme_resultat_csv_et_xlsx(jeu_csv, jeu_xlsx):
    df_csv, q_csv = nettoyer_candidatures(lire_export(jeu_csv / f"candidatures_{ANNEE}.csv"))
    df_xlsx, q_xlsx = nettoyer_candidatures(lire_export(jeu_xlsx / f"candidatures_{ANNEE}.xlsx"))
    pd.testing.assert_frame_equal(df_csv, df_xlsx)
    assert q_csv == q_xlsx
    s_csv, qs_csv = nettoyer_sessions(lire_export(jeu_csv / f"sessions_{ANNEE}.csv"))
    s_xlsx, qs_xlsx = nettoyer_sessions(lire_export(jeu_xlsx / f"sessions_{ANNEE}.xlsx"))
    pd.testing.assert_frame_equal(s_csv, s_xlsx)
    assert qs_csv == qs_xlsx


def test_reproductibilite_du_nettoyage(jeu_csv):
    brut_c = lire_export(jeu_csv / f"candidatures_{ANNEE}.csv")
    df1, q1 = nettoyer_candidatures(brut_c)
    df2, q2 = nettoyer_candidatures(brut_c)
    pd.testing.assert_frame_equal(df1, df2)
    assert q1 == q2
    brut_s = lire_export(jeu_csv / f"sessions_{ANNEE}.csv")
    s1, qs1 = nettoyer_sessions(brut_s)
    s2, qs2 = nettoyer_sessions(brut_s)
    pd.testing.assert_frame_equal(s1, s2)
    assert qs1 == qs2
