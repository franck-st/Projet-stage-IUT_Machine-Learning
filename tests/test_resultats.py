import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.modeles import construire_pretraitement, construire_X, construire_y, probabilites_modele
from src.preparation import FEATURES_ADMISSION
from src.resultats import (
    NB_BACS_FOURCHETTE,
    appliquer_fourchette,
    calculer_marges_erreur,
    motif_recommandation,
    points_a_travailler,
    preparer_candidats_recommandation,
    top_formations_par_candidat,
)


def frame_admission(n, graine):
    rng = np.random.RandomState(graine)
    return pd.DataFrame(
        {
            "candidature_id": [f"C{graine}-{i}" for i in range(n)],
            "candidat_id": [f"K{graine}-{i}" for i in range(n)],
            "annee": [2024] * n,
            "partition": ["test"] * n,
            "formation_code": ["GI-N1"] * n,
            "date_concours": pd.to_datetime(["2024-07-10"] * n),
            "genre": rng.choice(["M", "F"], n),
            "region": rng.choice(["Centre", "Littoral"], n),
            "diplome_type": rng.choice(["BAC", "GCE_A_LEVEL", "AUTRE"], n),
            "note_bac": rng.uniform(8, 16, n),
            "note_maths": rng.uniform(5, 18, n),
            "note_francais": rng.uniform(5, 18, n),
            "note_sciences": rng.uniform(5, 18, n),
            "domaine": rng.choice(["GI", "GMP"], n),
            "niveau": rng.choice([1, 3, 4, 5], n),
            "places": rng.choice([55, 75, 95], n),
            "coef_maths": [3.0] * n,
            "coef_francais": [1.0] * n,
            "coef_sciences": [2.0] * n,
            "nb_sessions_terminees": rng.randint(0, 6, n),
            "moyenne_scores": rng.uniform(5, 18, n),
            "duree_totale_minutes": rng.randint(0, 300, n),
            "admis": rng.randint(0, 2, n),
        }
    )


def artefact_local(graine=0, n=300):
    df = frame_admission(n, graine)
    pretraitement = construire_pretraitement(avec_scaling=True)
    X = pretraitement.fit_transform(construire_X(df))
    modele = LogisticRegression(max_iter=300, random_state=graine).fit(X, construire_y(df))
    return {
        "pretraitement": pretraitement,
        "modele": modele,
        "calibrateur": None,
        "features": list(FEATURES_ADMISSION),
    }


def marges_exemple(marge=0.1, global_=0.2):
    return {
        "global": global_,
        "par_bac": {b: marge for b in range(NB_BACS_FOURCHETTE)},
        "effectifs": {b: 100 for b in range(NB_BACS_FOURCHETTE)},
        "quantile": 0.8,
        "effectif_min": 30,
        "nb_bacs": NB_BACS_FOURCHETTE,
        "nb_lignes": 1000,
    }


def test_fourchette_bornes_et_marge():
    f = appliquer_fourchette([0.05, 0.5, 0.97], marges_exemple(marge=0.1))
    # p = 0.05 : borne basse écrêtée à 0, marge stockée intacte.
    assert f.loc[0, "borne_basse"] == 0.0
    assert f.loc[0, "borne_haute"] == pytest.approx(0.15)
    assert f.loc[0, "marge_erreur"] == pytest.approx(0.1)
    # p = 0.5 : fourchette symétrique.
    assert f.loc[1, "borne_basse"] == pytest.approx(0.4)
    assert f.loc[1, "borne_haute"] == pytest.approx(0.6)
    # p = 0.97 : borne haute écrêtée à 1.
    assert f.loc[2, "borne_basse"] == pytest.approx(0.87)
    assert f.loc[2, "borne_haute"] == 1.0


def test_fourchette_invariant_apres_arrondi():
    # L'arrondi à 6 décimales ne doit jamais casser 0 <= bb <= p <= bh <= 1.
    rng = np.random.RandomState(42)
    p = rng.uniform(0, 1, 5000)
    p = np.concatenate([p, [0.0, 1.0, 0.9999999, 0.0000001, 0.5]])
    marges = marges_exemple(marge=0.37, global_=0.37)
    f = appliquer_fourchette(p, marges)
    assert (f["borne_basse"] >= 0).all()
    assert (f["borne_basse"] <= f["probabilite"]).all()
    assert (f["probabilite"] <= f["borne_haute"]).all()
    assert (f["borne_haute"] <= 1).all()
    assert (f["marge_erreur"] >= 0).all()


def test_marges_repli_global_pour_bacs_peu_remplis():
    # Bac 0 : 50 lignes p=0.05, y=0 -> erreurs 0.05.
    # Bac 5 : 40 lignes p=0.55, y=1 -> erreurs 0.45.
    # Bac 9 : 5 lignes p=0.95, y=0 -> erreurs 0.95, effectif < 30 -> repli global.
    p = np.concatenate([np.full(50, 0.05), np.full(40, 0.55), np.full(5, 0.95)])
    y = np.concatenate([np.zeros(50), np.ones(40), np.zeros(5)])
    marges = calculer_marges_erreur(y, p, effectif_min=30)
    # Quantile 80 % global : 95 erreurs triées, position 75.2 -> 0.45.
    assert marges["global"] == pytest.approx(0.45)
    assert marges["par_bac"][0] == pytest.approx(0.05)
    assert marges["par_bac"][5] == pytest.approx(0.45)
    # Bac 9 peu rempli : repli sur le global, pas sur ses propres erreurs (0.95).
    assert marges["effectifs"][9] == 5
    assert marges["par_bac"][9] == pytest.approx(marges["global"])
    # Bacs vides : repli global aussi.
    assert marges["par_bac"][1] == pytest.approx(marges["global"])
    assert marges["nb_lignes"] == 95


def test_marges_ignore_les_valeurs_manquantes():
    p = np.array([0.05] * 50 + [np.nan])
    y = np.array([0.0] * 50 + [1.0])
    marges = calculer_marges_erreur(y, p, effectif_min=30)
    assert marges["nb_lignes"] == 50
    assert marges["par_bac"][0] == pytest.approx(0.05)


def test_absence_de_fuite_admis_genre_region_identifiants():
    artefact = artefact_local()
    df = frame_admission(60, graine=7)
    reference = probabilites_modele(artefact, df)

    modifie = df.copy()
    modifie["admis"] = 1 - modifie["admis"]
    modifie["genre"] = "X"
    modifie["region"] = "Inconnue"
    modifie["annee"] = 1999
    modifie["partition"] = "train"
    modifie["candidature_id"] = "AUTRE"
    modifie["candidat_id"] = "AUTRE"
    modifie["formation_code"] = "AUTRE"
    modifie["date_concours"] = pd.to_datetime(["1999-01-01"] * len(modifie))
    assert np.allclose(reference, probabilites_modele(artefact, modifie))

    X = construire_X(modifie)
    for interdite in [
        "admis",
        "genre",
        "region",
        "annee",
        "partition",
        "candidature_id",
        "candidat_id",
        "formation_code",
        "date_concours",
    ]:
        assert interdite not in X.columns
    assert list(X.columns) == FEATURES_ADMISSION


def test_top3_departage_deterministe():
    scores = pd.DataFrame(
        {
            "candidat_id": ["A"] * 5 + ["B"] * 2,
            "formation_code": ["F1", "F2", "F3", "F4", "F5", "F1", "F2"],
            "probabilite": [0.9, 0.9, 0.8, 0.7, 0.7, 0.5, 0.5],
        }
    )
    top = top_formations_par_candidat(scores, 3)
    a = top[top["candidat_id"] == "A"].sort_values("rang_conseil")
    # Égalités de probabilité départagées par formation_code croissant.
    assert list(a["formation_code"]) == ["F1", "F2", "F3"]
    assert list(a["rang_conseil"]) == [1, 2, 3]
    # B n'a que deux formations : deux lignes, pas trois.
    b = top[top["candidat_id"] == "B"].sort_values("rang_conseil")
    assert list(b["formation_code"]) == ["F1", "F2"]
    assert list(b["rang_conseil"]) == [1, 2]
    # L'ordre d'entrée ne change rien.
    melange = scores.sample(frac=1.0, random_state=1)
    top2 = top_formations_par_candidat(melange, 3)
    cle = ["candidat_id", "rang_conseil"]
    assert list(top.sort_values(cle)["formation_code"]) == list(
        top2.sort_values(cle)["formation_code"]
    )


def test_preparer_candidats_une_ligne_par_candidat():
    df = pd.DataFrame(
        {
            "candidature_id": ["C1", "C2", "C3"],
            "candidat_id": ["A", "A", "B"],
            "date_concours": pd.to_datetime(["2024-07-01", "2024-07-15", "2024-07-10"]),
            "note_maths": [10.0, 12.0, 9.0],
        }
    )
    resultat = preparer_candidats_recommandation(df)
    assert len(resultat) == 2
    # Candidature la plus récente retenue pour A.
    a = resultat[resultat["candidat_id"] == "A"].iloc[0]
    assert a["candidature_id"] == "C2"
    # À date égale, le plus petit candidature_id.
    df2 = pd.DataFrame(
        {
            "candidature_id": ["C9", "C4"],
            "candidat_id": ["A", "A"],
            "date_concours": pd.to_datetime(["2024-07-15", "2024-07-15"]),
            "note_maths": [10.0, 12.0],
        }
    )
    resultat2 = preparer_candidats_recommandation(df2)
    assert resultat2.iloc[0]["candidature_id"] == "C4"


def test_points_a_travailler_regles_deterministes():
    fragile = {
        "note_maths": 6.0,
        "note_francais": 12.0,
        "note_sciences": 11.0,
        "note_bac": 13.0,
        "nb_sessions_terminees": 0,
        "moyenne_scores": None,
        "duree_totale_minutes": 0,
    }
    texte = points_a_travailler(fragile)
    assert "mathématiques fragile (6.0/20)" in texte
    assert "aucune session d'entraînement terminée" in texte

    # Égalité de notes : départage alphabétique déterministe (français < maths).
    egalite = {
        "note_maths": 8.0,
        "note_francais": 8.0,
        "note_sciences": 15.0,
        "note_bac": 15.0,
        "nb_sessions_terminees": 3,
        "moyenne_scores": 14.0,
        "duree_totale_minutes": 120,
    }
    texte_egalite = points_a_travailler(egalite)
    assert "français fragile (8.0/20)" in texte_egalite
    assert texte_egalite == points_a_travailler(dict(egalite))

    score_faible = dict(egalite, note_maths=12.0, note_francais=12.0, moyenne_scores=7.5)
    assert "score moyen aux sessions faible (7.5/20)" in points_a_travailler(score_faible)

    sans_point_faible = {
        "note_maths": 12.0,
        "note_francais": 13.0,
        "note_sciences": 14.0,
        "note_bac": 15.0,
        "nb_sessions_terminees": 2,
        "moyenne_scores": 12.0,
        "duree_totale_minutes": 90,
    }
    assert "aucun point faible" in points_a_travailler(sans_point_faible)

    # Valeurs manquantes : pas de plantage, texte déterministe.
    incomplet = {cle: None for cle in sans_point_faible}
    texte_incomplet = points_a_travailler(incomplet)
    assert "aucune session" in texte_incomplet
    assert texte_incomplet == points_a_travailler(dict(incomplet))


def test_motif_ne_garantit_pas_admission():
    motif = motif_recommandation(1, 0.834, 40)
    assert "Rang 1" in motif
    assert "83.4%" in motif
    assert "40 formations" in motif
    assert "ne garantit pas l'admission" in motif
