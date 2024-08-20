import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from src.modeles import (
    NUMERIQUES_ADMISSION,
    CalibrateurPlatt,
    calibrer_et_evaluer_test,
    choisir_k,
    clusterer_profil,
    comparer_k,
    construire_pretraitement,
    construire_X,
    construire_X_profil,
    construire_y,
    decrire_cluster,
    doit_activer_clustering,
    entrainer_candidats,
    evaluer_groupes,
    meilleur_candidat,
    metriques_binaires,
    predire_clusters,
    probabilites_modele,
    recharger_artefact,
    remplace_actif,
    sauvegarder_artefact,
    table_calibration,
)
from src.preparation import FEATURES_ADMISSION, FEATURES_PROFIL


def frame_admission(n, graine, decalage=0.0, partition="train"):
    rng = np.random.RandomState(graine)
    df = pd.DataFrame(
        {
            "candidature_id": [f"C{graine}-{i}" for i in range(n)],
            "candidat_id": [f"K{graine}-{i}" for i in range(n)],
            "annee": [2022] * n,
            "partition": [partition] * n,
            "formation_code": ["GI-N1"] * n,
            "date_concours": pd.to_datetime(["2022-07-10"] * n),
            "genre": rng.choice(["M", "F"], n),
            "region": rng.choice(["Centre", "Littoral"], n),
            "diplome_type": rng.choice(["BAC", "GCE_A_LEVEL", "AUTRE"], n),
            "note_bac": rng.uniform(8, 16, n) + decalage,
            "note_maths": rng.uniform(5, 18, n) + decalage,
            "note_francais": rng.uniform(5, 18, n) + decalage,
            "note_sciences": rng.uniform(5, 18, n) + decalage,
            "domaine": rng.choice(["GI", "GMP"], n),
            "niveau": rng.choice([1, 3, 4, 5], n),
            "places": rng.choice([55, 75, 95], n),
            "coef_maths": [3.0] * n,
            "coef_francais": [1.0] * n,
            "coef_sciences": [2.0] * n,
            "nb_sessions_terminees": rng.randint(0, 6, n),
            "moyenne_scores": rng.uniform(5, 18, n) + decalage,
            "duree_totale_minutes": rng.randint(0, 300, n),
            "admis": rng.randint(0, 2, n),
        }
    )
    manquantes = df.sample(frac=0.1, random_state=graine).index
    df.loc[manquantes, "note_maths"] = None
    df.loc[manquantes, "moyenne_scores"] = None
    return df


@pytest.fixture(scope="module")
def candidats_exemple():
    train = frame_admission(300, graine=1, decalage=0.0, partition="train")
    validation = frame_admission(120, graine=2, decalage=5.0, partition="validation")
    validation.loc[validation.index[:5], "domaine"] = "DOMAINE_INCONNU"
    return train, validation, entrainer_candidats(train, validation)


def test_metriques_connues_parfaites():
    m = metriques_binaires([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert m["effectif"] == 4
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["rappel"] == 1.0
    assert m["f1"] == 1.0
    assert m["auc"] == 1.0
    assert m["brier"] == pytest.approx((0.01 + 0.16 + 0.16 + 0.01) / 4)
    assert m["matrice_confusion"] == {"vn": 2, "fp": 0, "fn": 0, "vp": 2}


def test_metriques_connues_avec_erreurs():
    m = metriques_binaires([0, 0, 1, 1], [0.6, 0.1, 0.4, 0.9])
    assert m["accuracy"] == 0.5
    assert m["precision"] == 0.5
    assert m["rappel"] == 0.5
    assert m["f1"] == 0.5
    assert m["auc"] == pytest.approx(0.75)
    assert m["brier"] == pytest.approx((0.36 + 0.01 + 0.36 + 0.01) / 4)
    assert m["matrice_confusion"] == {"vn": 1, "fp": 1, "fn": 1, "vp": 1}


def test_auc_none_sans_deux_classes():
    m = metriques_binaires([0] * 10, [0.2] * 10)
    assert m["auc"] is None
    assert m["f1"] == 0.0
    assert m["matrice_confusion"] == {"vn": 10, "fp": 0, "fn": 0, "vp": 0}


def test_groupes_sans_deux_classes_ne_planent_pas():
    df = pd.DataFrame(
        {"admis": [0, 0, 0, 1, 1], "genre": ["M", "M", "F", "F", "F"], "region": ["Centre"] * 5}
    )
    probabilites = [0.1, 0.2, 0.3, 0.8, 0.9]
    par_groupe = {l["groupe_valeur"]: l for l in evaluer_groupes(df, probabilites, "genre")}
    assert par_groupe["M"]["auc"] is None
    assert par_groupe["M"]["effectif"] == 2
    assert par_groupe["F"]["auc"] == 1.0
    lignes_region = evaluer_groupes(df, probabilites, "region")
    assert lignes_region[0]["groupe_valeur"] == "Centre"
    assert lignes_region[0]["auc"] == 1.0


def test_groupe_regroupe_les_valeurs_manquantes():
    df = pd.DataFrame({"admis": [0, 1, 1], "genre": [None, "F", None]})
    lignes = evaluer_groupes(df, [0.1, 0.9, 0.2], "genre")
    assert {l["groupe_valeur"] for l in lignes} == {"(non renseigné)", "F"}


def test_table_calibration_bacs():
    y = np.array([0] * 5 + [1] * 5)
    p = np.linspace(0.05, 0.95, 10)
    bins = table_calibration(y, p)
    assert len(bins) == 10
    assert [b["bin_id"] for b in bins] == list(range(10))
    assert sum(b["effectif"] for b in bins) == 10
    for b in bins:
        assert b["effectif"] == 1
        assert b["borne_inf"] <= b["probabilite_moyenne"] <= b["borne_sup"]
    assert bins[0]["taux_observe"] == 0.0
    assert bins[9]["taux_observe"] == 1.0


def test_table_calibration_bacs_vides():
    bins = table_calibration([0, 1], [0.05, 0.15])
    vides = [b for b in bins if b["effectif"] == 0]
    assert len(vides) == 8
    assert all(b["probabilite_moyenne"] is None and b["taux_observe"] is None for b in vides)


def test_remplacement_accepte_si_f1_mieux_sans_degrader_auc_ni_brier():
    actif = {"f1": 0.50, "auc": 0.80, "brier": 0.10}
    assert remplace_actif(actif, {"f1": 0.55, "auc": 0.80, "brier": 0.10})
    assert remplace_actif(actif, {"f1": 0.55, "auc": 0.85, "brier": 0.09})


def test_remplacement_refuse_si_auc_ou_brier_degrade():
    actif = {"f1": 0.50, "auc": 0.80, "brier": 0.10}
    assert not remplace_actif(actif, {"f1": 0.55, "auc": 0.79, "brier": 0.10})
    assert not remplace_actif(actif, {"f1": 0.55, "auc": 0.80, "brier": 0.11})
    assert not remplace_actif(actif, {"f1": 0.55, "auc": None, "brier": 0.10})


def test_remplacement_refuse_si_f1_non_meilleur():
    actif = {"f1": 0.50, "auc": 0.80, "brier": 0.10}
    assert not remplace_actif(actif, {"f1": 0.50, "auc": 0.90, "brier": 0.05})
    assert not remplace_actif(actif, {"f1": 0.40, "auc": 0.90, "brier": 0.05})


def test_sans_actif_le_meilleur_candidat_gagne():
    assert remplace_actif(None, {"f1": 0.1, "auc": 0.5, "brier": 0.9})
    candidats = [
        {"nom": "reference", "metriques": {"f1": 0.0, "auc": 0.5, "brier": 0.09}},
        {"nom": "logistique", "metriques": {"f1": 0.62, "auc": 0.84, "brier": 0.08}},
        {"nom": "arbres", "metriques": {"f1": 0.62, "auc": 0.86, "brier": 0.09}},
    ]
    assert meilleur_candidat(candidats)["nom"] == "arbres"
    candidats[2]["metriques"] = {"f1": 0.62, "auc": 0.84, "brier": 0.07}
    assert meilleur_candidat(candidats)["nom"] == "arbres"
    candidats[0]["metriques"] = {"f1": 0.70, "auc": 0.70, "brier": 0.20}
    assert meilleur_candidat(candidats)["nom"] == "reference"


def test_x_ne_contient_que_les_features_autorisees():
    X = construire_X(frame_admission(20, graine=1))
    assert list(X.columns) == FEATURES_ADMISSION
    interdits = {
        "candidature_id",
        "candidat_id",
        "formation_code",
        "annee",
        "partition",
        "genre",
        "region",
        "date_concours",
        "admis",
    }
    assert interdits.isdisjoint(X.columns)
    assert X["note_maths"].isna().any()


def test_x_profil_ne_contient_que_les_features_profil():
    X = construire_X_profil(frame_admission(5, graine=1))
    assert list(X.columns) == FEATURES_PROFIL
    assert {"candidat_id", "annee", "partition", "genre", "region", "admis"}.isdisjoint(X.columns)


def test_pretraitement_ajuste_sur_le_train_uniquement():
    train = frame_admission(300, graine=1, decalage=0.0)
    validation = frame_admission(100, graine=2, decalage=5.0)
    validation.loc[validation.index[:10], "diplome_type"] = "DIPLOME_INCONNU"
    pretraitement = construire_pretraitement(avec_scaling=True)
    pretraitement.fit(construire_X(train))
    idx = NUMERIQUES_ADMISSION.index("note_maths")
    imputeur = pretraitement.named_transformers_["numeriques"].named_steps["imputation"]
    assert imputeur.statistics_[idx] == pytest.approx(train["note_maths"].median())
    assert train["note_maths"].median() != pytest.approx(validation["note_maths"].median())
    scaler = pretraitement.named_transformers_["numeriques"].named_steps["scaling"]
    attendu = train["note_maths"].fillna(train["note_maths"].median()).mean()
    assert scaler.mean_[idx] == pytest.approx(attendu)
    # catégorie inconnue en validation : ignorée, sans erreur ni NaN
    Xt = pretraitement.transform(construire_X(validation))
    assert np.isfinite(Xt).all()


def test_chaine_complete_sans_fuite(candidats_exemple):
    train, validation, candidats = candidats_exemple
    test = frame_admission(80, graine=3, decalage=10.0, partition="test")
    assert [c["nom"] for c in candidats] == ["reference", "logistique", "arbres"]
    for c in candidats:
        assert c["metriques_validation"]["effectif"] == len(validation)
        assert {g["groupe_type"] for g in c["groupes_validation"]} == {"genre", "region"}
        imputeur = c["pretraitement"].named_transformers_["numeriques"].named_steps["imputation"]
        idx = NUMERIQUES_ADMISSION.index("note_maths")
        assert imputeur.statistics_[idx] == pytest.approx(train["note_maths"].median())

    gagne = next(c for c in candidats if c["nom"] == "logistique")
    y_validation = construire_y(validation)
    resultat = calibrer_et_evaluer_test(gagne, y_validation, test)
    assert resultat["calibrateur"].regression is not None
    assert resultat["calibrateur"].n_lignes_ajustement == len(validation)
    assert resultat["metriques_test"]["effectif"] == len(test)
    assert sum(b["effectif"] for b in resultat["bins_test"]) == len(test)
    assert sum(b["effectif"] for b in resultat["bins_validation"]) == len(validation)

    # Inverser toutes les étiquettes de test ne change ni le calibrateur ni les probabilités :
    # il n'a été ajusté que sur les lignes de validation.
    test_inverse = test.copy()
    test_inverse["admis"] = 1 - test_inverse["admis"]
    autre = calibrer_et_evaluer_test(gagne, y_validation, test_inverse)
    assert np.allclose(autre["calibrateur"].regression.coef_, resultat["calibrateur"].regression.coef_)
    assert np.allclose(autre["probas_test"], resultat["probas_test"])


def test_calibrateur_platt_monotone_et_borne():
    rng = np.random.RandomState(0)
    probas = rng.uniform(0.05, 0.95, 200)
    y = (rng.uniform(size=200) < probas).astype(int)
    cal = CalibrateurPlatt().fit(probas, y)
    assert cal.n_lignes_ajustement == 200
    sortie = cal.predict_proba([0.1, 0.5, 0.9])
    assert np.all(np.diff(sortie) > 0)
    assert ((sortie >= 0) & (sortie <= 1)).all()


def test_calibrateur_platt_une_seule_classe_reste_constant():
    cal = CalibrateurPlatt().fit([0.1, 0.2, 0.3], [0, 0, 0])
    assert cal.n_lignes_ajustement == 3
    assert np.allclose(cal.predict_proba([0.1, 0.9]), 0.0)


def test_artefact_modele_sauvegarde_puis_recharge(candidats_exemple, tmp_path):
    _, validation, candidats = candidats_exemple
    c = next(c for c in candidats if c["nom"] == "logistique")
    artefact = {
        "nom": c["nom"],
        "version": "test-logistique",
        "famille": c["famille"],
        "pretraitement": c["pretraitement"],
        "modele": c["modele"],
        "calibrateur": CalibrateurPlatt().fit(c["probas_validation"], construire_y(validation)),
        "features": list(FEATURES_ADMISSION),
        "metadonnees": {"graine": 42},
    }
    chemin = sauvegarder_artefact(artefact, data_dir=tmp_path)
    assert chemin == "modeles/test-logistique.joblib"
    recharge = recharger_artefact(chemin, data_dir=tmp_path)
    assert recharge["features"] == FEATURES_ADMISSION
    assert recharge["metadonnees"]["graine"] == 42
    df = frame_admission(25, graine=7, decalage=3.0)
    assert np.allclose(probabilites_modele(recharge, df), probabilites_modele(artefact, df))
    brut = probabilites_modele(dict(artefact, calibrateur=None), df)
    assert not np.allclose(brut, probabilites_modele(artefact, df))


def test_round_trip_joblib_venv_vers_venv(candidats_exemple, tmp_path):
    # Aller-retour requis : venv -> venv, avec joblib des deux côtés.
    _, validation, candidats = candidats_exemple
    c = next(c for c in candidats if c["nom"] == "logistique")
    artefact = {
        "nom": c["nom"],
        "version": "test-round-trip-joblib",
        "famille": c["famille"],
        "pretraitement": c["pretraitement"],
        "modele": c["modele"],
        "calibrateur": CalibrateurPlatt().fit(c["probas_validation"], construire_y(validation)),
        "features": list(FEATURES_ADMISSION),
        "metadonnees": {"graine": 42},
    }
    chemin = sauvegarder_artefact(artefact, data_dir=tmp_path)
    brut = (tmp_path / chemin).read_bytes()
    # un vrai dump joblib marque ses tableaux numpy (NumpyArrayWrapper)
    assert b"joblib" in brut
    relu_direct = joblib.load(tmp_path / chemin)
    relu_fonction = recharger_artefact(chemin, data_dir=tmp_path)
    df = frame_admission(25, graine=7, decalage=3.0)
    attendu = probabilites_modele(artefact, df)
    assert np.allclose(probabilites_modele(relu_direct, df), attendu)
    assert np.allclose(probabilites_modele(relu_fonction, df), attendu)


def test_comparer_k_trouve_le_nombre_de_groupes():
    X, _ = make_blobs(n_samples=1500, n_features=7, centers=3, cluster_std=0.5, random_state=42)
    silhouettes = comparer_k(X, ks=range(2, 6), taille_echantillon=800)
    assert set(silhouettes) == {2, 3, 4, 5}
    assert silhouettes[3] == max(silhouettes.values())
    assert choisir_k(silhouettes) == 3


def test_choisir_k_departage_par_le_plus_petit_k():
    assert choisir_k({2: 0.5, 3: 0.5, 4: 0.4}) == 2
    assert choisir_k({2: 0.3, 5: 0.6}) == 5


def test_activation_clustering_exige_une_silhouette_strictement_meilleure():
    assert doit_activer_clustering(None, 0.40)
    assert doit_activer_clustering({"silhouette": 0.30}, 0.40)
    assert not doit_activer_clustering({"silhouette": 0.40}, 0.40)
    assert not doit_activer_clustering({"silhouette": 0.50}, 0.40)
    assert not doit_activer_clustering({"silhouette": None}, 0.40)
    # Écart observé entre deux exécutions identiques sur le jeu complet.
    assert not doit_activer_clustering(
        {"silhouette": 0.2547763242467508}, 0.2547763244903848
    )
    assert doit_activer_clustering({"silhouette": 0.40}, 0.40 + 2e-9)


def frame_profil(n, graine):
    X, _ = make_blobs(n_samples=n, n_features=7, centers=3, cluster_std=0.5, random_state=graine)
    df = pd.DataFrame(X, columns=FEATURES_PROFIL)
    df.insert(0, "candidat_id", [f"K{i}" for i in range(n)])
    df["annee"] = 2022
    df["partition"] = "train"
    return df


def test_clustering_complet_sur_petites_donnees(tmp_path):
    df = frame_profil(1200, graine=42)
    resultat = clusterer_profil(df, ks=range(2, 6))
    assert resultat["k"] == 3
    assert len(resultat["clusters"]) == 3
    assert sum(c["effectif"] for c in resultat["clusters"]) == len(df)
    for c in resultat["clusters"]:
        assert c["nom"].startswith("Cluster")
        assert c["description"]
        assert set(c["centre"]) == set(FEATURES_PROFIL)
    chemin = sauvegarder_artefact(resultat["artefact"], data_dir=tmp_path)
    assert chemin.startswith("modeles/")
    recharge = recharger_artefact(chemin, data_dir=tmp_path)
    assert recharge["k"] == 3
    assert np.array_equal(predire_clusters(recharge, df), resultat["etiquettes"])


def test_decrire_cluster_depuis_les_centres():
    reference = {
        "note_bac": 11.0,
        "note_maths": 11.0,
        "note_francais": 11.0,
        "note_sciences": 11.0,
        "nb_sessions_terminees": 2.0,
        "moyenne_scores": 10.0,
        "duree_totale_minutes": 100.0,
    }
    centre_fort = dict(reference, note_bac=14.0, nb_sessions_terminees=6.0, moyenne_scores=15.0)
    d = decrire_cluster(centre_fort, reference, 0, 500)
    assert "solides" in d["nom"]
    assert "très entraînés" in d["nom"]
    assert "500 candidats" in d["description"]
    assert set(d["centre"]) == set(FEATURES_PROFIL)

    centre_faible = dict(reference, note_bac=6.0, note_maths=2.0, nb_sessions_terminees=1.0)
    d2 = decrire_cluster(centre_faible, reference, 1, 300)
    assert "fragiles" in d2["nom"]
    assert "peu entraînés" in d2["nom"]
    assert "mathématiques" in d2["description"]
