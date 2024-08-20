import pandas as pd
import pytest

from src.preparation import (
    CIBLE_ADMISSION,
    FEATURES_ADMISSION,
    FEATURES_PROFIL,
    METADONNEES_ADMISSION,
    agreger_sessions,
    construire_admission,
    construire_profil,
    partition_de,
)


def references(date_concours="2024-07-10"):
    return pd.DataFrame(
        {
            "candidature_id": ["C1"],
            "candidat_id": ["CAND1"],
            "date_concours": pd.to_datetime([date_concours]),
        }
    )


def une_session(session_id, date_session, duree=60, score=10.0, termine=1, candidat_id="CAND1"):
    return {
        "session_id": session_id,
        "candidat_id": candidat_id,
        "date_session": pd.Timestamp(date_session) if date_session else pd.NaT,
        "duree_minutes": duree,
        "score_sur20": score,
        "termine": termine,
    }


def frame_sessions(*lignes):
    df = pd.DataFrame(
        lignes,
        columns=["session_id", "candidat_id", "date_session", "duree_minutes", "score_sur20", "termine"],
    )
    df["date_session"] = pd.to_datetime(df["date_session"])
    for colonne in ["duree_minutes", "score_sur20", "termine"]:
        df[colonne] = pd.to_numeric(df[colonne])
    return df


def mini_candidatures():
    return pd.DataFrame(
        {
            "candidature_id": ["C1", "C2"],
            "candidat_id": ["CAND1", "CAND2"],
            "annee": [2023, 2024],
            "formation_code": ["GI-N1", "GI-N1"],
            "date_concours": pd.to_datetime(["2023-07-10", "2024-07-10"]),
            "note_maths": [10.0, 12.0],
            "note_francais": [11.0, 13.0],
            "note_sciences": [9.0, 14.0],
            "admis": [1, 0],
            "genre": ["M", "F"],
            "region": ["Centre", "Littoral"],
            "diplome_type": ["BAC", "BAC"],
            "note_bac": [12.0, 13.0],
        }
    )


def mini_formations():
    return pd.DataFrame(
        {
            "formation_code": ["GI-N1", "GI-N1"],
            "annee": [2023, 2024],
            "domaine": ["GI", "GI"],
            "niveau": [1, 1],
            "places": [75, 75],
            "coef_maths": [3.0, 3.0],
            "coef_francais": [1.0, 1.0],
            "coef_sciences": [2.0, 2.0],
        }
    )


def test_features_admission_excluent_identifiants_metadonnees_et_cible():
    assert set(FEATURES_ADMISSION) == {
        "note_maths", "note_francais", "note_sciences", "note_bac",
        "diplome_type", "domaine", "niveau", "places",
        "coef_maths", "coef_francais", "coef_sciences",
        "nb_sessions_terminees", "moyenne_scores", "duree_totale_minutes",
    }
    interdites = {
        "candidature_id", "candidat_id", "formation_code", "annee", "partition",
        "genre", "region", "date_concours", "admis", "rang", "score", "decision",
    }
    assert interdites.isdisjoint(FEATURES_ADMISSION)
    assert set(METADONNEES_ADMISSION).isdisjoint(FEATURES_ADMISSION)
    assert CIBLE_ADMISSION == "admis"
    assert CIBLE_ADMISSION not in FEATURES_ADMISSION


def test_features_profil_sont_numeriques_et_sans_cible():
    assert set(FEATURES_PROFIL) == {
        "note_bac", "note_maths", "note_francais", "note_sciences",
        "nb_sessions_terminees", "moyenne_scores", "duree_totale_minutes",
    }
    assert "admis" not in FEATURES_PROFIL
    assert {"candidat_id", "annee", "partition", "genre", "region"}.isdisjoint(FEATURES_PROFIL)


def test_session_le_jour_ou_apres_le_concours_est_exclue():
    sessions = frame_sessions(
        une_session("S1", "2024-07-09", duree=60, score=10.0),
        une_session("S2", "2024-07-10", duree=60, score=20.0),
        une_session("S3", "2024-07-11", duree=60, score=20.0),
        une_session("S4", None, duree=60, score=20.0),
    )
    ligne = agreger_sessions(references("2024-07-10"), sessions, ["candidature_id"]).iloc[0]
    assert ligne["nb_sessions_terminees"] == 1
    assert ligne["moyenne_scores"] == 10.0
    assert ligne["duree_totale_minutes"] == 60


def test_sessions_non_terminees_ou_sans_score_ne_fausent_pas_la_moyenne():
    sessions = frame_sessions(
        une_session("S1", "2024-06-01", duree=30, score=None, termine=1),
        une_session("S2", "2024-06-02", duree=45, score=12.0, termine=1),
        une_session("S3", "2024-06-03", duree=90, score=18.0, termine=0),
        une_session("S4", "2024-06-04", duree=90, score=18.0, termine=None),
    )
    ligne = agreger_sessions(references("2024-07-10"), sessions, ["candidature_id"]).iloc[0]
    assert ligne["nb_sessions_terminees"] == 2
    assert ligne["moyenne_scores"] == 12.0
    assert ligne["duree_totale_minutes"] == 75


def test_aucun_score_exploitable_donne_une_moyenne_nulle():
    sessions = frame_sessions(
        une_session("S1", "2024-06-01", duree=30, score=None, termine=1),
        une_session("S2", "2024-06-02", duree=45, score=15.0, termine=0),
    )
    ligne = agreger_sessions(references("2024-07-10"), sessions, ["candidature_id"]).iloc[0]
    assert ligne["nb_sessions_terminees"] == 1
    assert pd.isna(ligne["moyenne_scores"])
    assert ligne["duree_totale_minutes"] == 30


def test_sans_session_les_compteurs_sont_a_zero():
    ligne = agreger_sessions(references("2024-07-10"), frame_sessions(), ["candidature_id"]).iloc[0]
    assert ligne["nb_sessions_terminees"] == 0
    assert ligne["duree_totale_minutes"] == 0
    assert pd.isna(ligne["moyenne_scores"])


def test_decoupage_temporel_fixe():
    assert [partition_de(a) for a in [2019, 2020, 2021, 2022]] == ["train"] * 4
    assert partition_de(2023) == "validation"
    assert partition_de(2024) == "test"
    with pytest.raises(ValueError):
        partition_de(2018)
    with pytest.raises(ValueError):
        partition_de(2025)


def test_construire_admission_expose_features_metadonnees_et_cible():
    sessions = frame_sessions(
        une_session("S1", "2023-07-01", duree=30, score=10.0, candidat_id="CAND1"),
        une_session("S2", "2024-01-15", duree=60, score=20.0, candidat_id="CAND1"),
        une_session("S3", "2024-07-01", duree=60, score=14.0, candidat_id="CAND2"),
    )
    admission = construire_admission(mini_candidatures(), mini_formations(), sessions)
    assert len(admission) == 2
    assert set(FEATURES_ADMISSION) <= set(admission.columns)
    assert set(METADONNEES_ADMISSION) <= set(admission.columns)
    assert CIBLE_ADMISSION in admission.columns
    assert dict(zip(admission["annee"], admission["partition"])) == {2023: "validation", 2024: "test"}
    par_id = admission.set_index("candidature_id")
    # S2 est postérieure au concours 2023 de CAND1 : elle ne compte pas pour C1.
    assert par_id.loc["C1", "nb_sessions_terminees"] == 1
    assert par_id.loc["C1", "moyenne_scores"] == 10.0
    assert par_id.loc["C1", "duree_totale_minutes"] == 30
    assert par_id.loc["C2", "nb_sessions_terminees"] == 1
    assert par_id.loc["C2", "moyenne_scores"] == 14.0
    assert par_id.loc["C2", "places"] == 75
    assert par_id.loc["C2", "admis"] == 0


def test_construire_profil_grain_candidat_annee_sans_cible():
    sessions = frame_sessions(
        une_session("S1", "2023-07-01", duree=30, score=10.0, candidat_id="CAND1"),
    )
    profil = construire_profil(mini_candidatures(), sessions)
    assert len(profil) == 2
    assert "admis" not in profil.columns
    assert set(FEATURES_PROFIL) <= set(profil.columns)
    assert not profil.duplicated(subset=["candidat_id", "annee"]).any()
    par_candidat = profil.set_index("candidat_id")
    assert par_candidat.loc["CAND1", "nb_sessions_terminees"] == 1
    assert par_candidat.loc["CAND1", "moyenne_scores"] == 10.0
    assert par_candidat.loc["CAND2", "nb_sessions_terminees"] == 0
    assert pd.isna(par_candidat.loc["CAND2", "moyenne_scores"])
    assert dict(zip(profil["annee"], profil["partition"])) == {2023: "validation", 2024: "test"}
