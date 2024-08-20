import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sqlalchemy import text
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preparation import CIBLE_ADMISSION, FEATURES_ADMISSION, FEATURES_PROFIL

GRAINE = 42
SEUIL = 0.5
NB_BACS_CALIBRATION = 10
TAILLE_ECHANTILLON_SILHOUETTE = 5000
KS_CLUSTERING = range(2, 9)
TOLERANCE_SILHOUETTE = 1e-9
NOMS_CANDIDATS = ["reference", "logistique", "arbres"]

CATEGORIELLES_ADMISSION = ["diplome_type", "domaine"]
NUMERIQUES_ADMISSION = [c for c in FEATURES_ADMISSION if c not in CATEGORIELLES_ADMISSION]

LIBELLES_PROFIL = {
    "note_bac": "note au bac (/20)",
    "note_maths": "mathématiques (/20)",
    "note_francais": "français (/20)",
    "note_sciences": "sciences (/20)",
    "nb_sessions_terminees": "sessions terminées (nombre)",
    "moyenne_scores": "score moyen aux sessions (/20)",
    "duree_totale_minutes": "minutes d'entraînement (total)",
}


def charger_admission(engine, partition: str) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(
            text(
                "SELECT * FROM pret_analyse.dataset_admission "
                "WHERE partition = :partition ORDER BY candidature_id"
            ),
            conn,
            params={"partition": partition},
        )


def charger_profils(engine, partition: str) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(
            text(
                "SELECT * FROM pret_analyse.dataset_profil "
                "WHERE partition = :partition ORDER BY candidat_id, annee"
            ),
            conn,
            params={"partition": partition},
        )


def construire_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES_ADMISSION].copy()
    for colonne in NUMERIQUES_ADMISSION:
        X[colonne] = pd.to_numeric(X[colonne], errors="coerce").astype(float)
    return X


def construire_y(df: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(df[CIBLE_ADMISSION], errors="coerce").astype(int).to_numpy()


def construire_X_profil(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES_PROFIL].copy()
    for colonne in FEATURES_PROFIL:
        X[colonne] = pd.to_numeric(X[colonne], errors="coerce").astype(float)
    return X


def construire_pretraitement(avec_scaling: bool) -> ColumnTransformer:
    etapes_numeriques = [("imputation", SimpleImputer(strategy="median"))]
    if avec_scaling:
        etapes_numeriques.append(("scaling", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeriques", Pipeline(etapes_numeriques), NUMERIQUES_ADMISSION),
            (
                "categoricielles",
                # Sortie dense : peu de modalités et HistGradientBoosting n'accepte pas le creux.
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORIELLES_ADMISSION,
            ),
        ]
    )


def construire_pretraitement_profil() -> Pipeline:
    return Pipeline(
        [("imputation", SimpleImputer(strategy="median")), ("scaling", StandardScaler())]
    )


def fabriquer_modele(nom: str):
    if nom == "reference":
        return (
            DummyClassifier(strategy="prior", random_state=GRAINE),
            False,
            "reference",
            {"strategie": "prior"},
        )
    if nom == "logistique":
        return (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=GRAINE),
            True,
            "lineaire",
            {"max_iter": 1000, "class_weight": "balanced", "solveur": "lbfgs", "C": 1.0},
        )
    if nom == "arbres":
        # HistGradientBoosting plutôt que RandomForest : bien plus rapide sur
        # 120 000 lignes et aussi performant sans réglage sur des features denses.
        return (
            HistGradientBoostingClassifier(random_state=GRAINE, class_weight="balanced"),
            False,
            "arbres",
            {
                "max_iter": 100,
                "learning_rate": 0.1,
                "class_weight": "balanced",
                "early_stopping": "auto",
            },
        )
    raise ValueError(f"Modèle inconnu : {nom}")


def metriques_binaires(y_true, probabilites, seuil: float = SEUIL) -> dict:
    y_true = np.asarray(y_true).astype(int)
    probabilites = np.asarray(probabilites, dtype=float)
    predictions = (probabilites >= seuil).astype(int)
    # labels forcés : la matrice reste 2x2 même si une classe est absente.
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    auc = None
    if len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, probabilites))
    return {
        "effectif": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "rappel": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "auc": auc,
        "brier": float(brier_score_loss(y_true, probabilites)),
        "matrice_confusion": {"vn": int(tn), "fp": int(fp), "fn": int(fn), "vp": int(tp)},
    }


def evaluer_groupes(df: pd.DataFrame, probabilites, colonne: str) -> list[dict]:
    y = construire_y(df)
    probabilites = np.asarray(probabilites, dtype=float)
    valeurs = df[colonne].fillna("(non renseigné)").astype(str).to_numpy()
    lignes = []
    for valeur in pd.unique(valeurs):
        masque = valeurs == valeur
        metriques = metriques_binaires(y[masque], probabilites[masque])
        lignes.append(
            {
                "groupe_type": colonne,
                "groupe_valeur": valeur,
                "effectif": metriques["effectif"],
                "accuracy": metriques["accuracy"],
                "precision": metriques["precision"],
                "rappel": metriques["rappel"],
                "f1": metriques["f1"],
                "auc": metriques["auc"],
                "brier": metriques["brier"],
            }
        )
    return lignes


def table_calibration(y_true, probabilites, nb_bacs: int = NB_BACS_CALIBRATION) -> list[dict]:
    y_true = np.asarray(y_true).astype(int)
    probabilites = np.asarray(probabilites, dtype=float)
    bornes = np.linspace(0.0, 1.0, nb_bacs + 1)
    bacs = np.asarray(
        pd.cut(probabilites, bins=bornes, include_lowest=True, labels=False)
    )
    lignes = []
    for b in range(nb_bacs):
        masque = bacs == b
        effectif = int(masque.sum())
        lignes.append(
            {
                "bin_id": b,
                "borne_inf": float(bornes[b]),
                "borne_sup": float(bornes[b + 1]),
                "effectif": effectif,
                "probabilite_moyenne": float(probabilites[masque].mean()) if effectif else None,
                "taux_observe": float(y_true[masque].mean()) if effectif else None,
            }
        )
    return lignes


class CalibrateurPlatt:
    # CalibratedClassifierCV(cv="prefit") existe en 1.5.0 mais cette forme est
    # appelée à disparaître ; on garde une calibration de Platt maison, ajustée
    # sur les seules lignes qu'on lui donne (2023) et séparée du modèle.
    def __init__(self):
        self.regression = None
        self.constante = None
        self.n_lignes_ajustement = 0

    def _logit(self, probabilites) -> np.ndarray:
        p = np.clip(np.asarray(probabilites, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, probabilites, y_true):
        y = np.asarray(y_true).astype(int)
        self.n_lignes_ajustement = int(len(y))
        if len(np.unique(y)) < 2:
            self.constante = float(y.mean())
            self.regression = None
        else:
            self.regression = LogisticRegression(max_iter=1000)
            self.regression.fit(self._logit(probabilites), y)
            self.constante = None
        return self

    def predict_proba(self, probabilites) -> np.ndarray:
        if self.regression is None:
            return np.full(len(probabilites), self.constante)
        return self.regression.predict_proba(self._logit(probabilites))[:, 1]


def remplace_actif(metriques_actif: dict | None, metriques_candidat: dict) -> bool:
    # Règle lue sur la validation 2023 uniquement : F1 strictement meilleur,
    # AUC et Brier non dégradés.
    if metriques_actif is None:
        return True
    if metriques_candidat["f1"] <= metriques_actif["f1"]:
        return False
    auc_actif = metriques_actif.get("auc")
    auc_candidat = metriques_candidat.get("auc")
    if auc_actif is not None and (auc_candidat is None or auc_candidat < auc_actif):
        return False
    return metriques_candidat["brier"] <= metriques_actif["brier"]


def cle_selection(candidat: dict) -> tuple:
    metriques = candidat["metriques"]
    auc = metriques.get("auc")
    return (metriques["f1"], auc if auc is not None else -1.0, -metriques["brier"])


def meilleur_candidat(candidats: list[dict]) -> dict:
    # Sans modèle actif : meilleur F1 de validation, puis AUC, puis Brier le plus bas.
    return max(candidats, key=cle_selection)


def entrainer_candidats(train: pd.DataFrame, validation: pd.DataFrame) -> list[dict]:
    X_train = construire_X(train)
    y_train = construire_y(train)
    X_validation = construire_X(validation)
    y_validation = construire_y(validation)
    candidats = []
    for nom in NOMS_CANDIDATS:
        modele, avec_scaling, famille, parametres = fabriquer_modele(nom)
        pretraitement = construire_pretraitement(avec_scaling)
        # Seul le train ajuste le prétraitement et le modèle.
        X_prepare = pretraitement.fit_transform(X_train)
        modele.fit(X_prepare, y_train)
        probas = modele.predict_proba(pretraitement.transform(X_validation))[:, 1]
        metriques = metriques_binaires(y_validation, probas)
        candidats.append(
            {
                "nom": nom,
                "famille": famille,
                "parametres": parametres,
                "pretraitement": pretraitement,
                "modele": modele,
                "probas_validation": probas,
                "metriques_validation": metriques,
                "groupes_validation": evaluer_groupes(validation, probas, "genre")
                + evaluer_groupes(validation, probas, "region"),
            }
        )
        print(f"{nom} : F1 validation = {metriques['f1']:.4f}, AUC = {metriques['auc']}")
    return candidats


def calibrer_et_evaluer_test(candidat: dict, y_validation, test: pd.DataFrame) -> dict:
    # Le calibrateur est ajusté sur 2023 uniquement, puis appliqué à 2024.
    calibrateur = CalibrateurPlatt().fit(candidat["probas_validation"], y_validation)
    X_test = construire_X(test)
    probas_brutes = candidat["modele"].predict_proba(
        candidat["pretraitement"].transform(X_test)
    )[:, 1]
    probas_test = calibrateur.predict_proba(probas_brutes)
    y_test = construire_y(test)
    return {
        "calibrateur": calibrateur,
        "probas_test": probas_test,
        "metriques_test": metriques_binaires(y_test, probas_test),
        "groupes_test": evaluer_groupes(test, probas_test, "genre")
        + evaluer_groupes(test, probas_test, "region"),
        "bins_test": table_calibration(y_test, probas_test),
        "bins_validation": table_calibration(
            y_validation, calibrateur.predict_proba(candidat["probas_validation"])
        ),
    }


def horodatage_version() -> str:
    # Microsecondes : deux exécutions lancées dans la même seconde restent distinctes.
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def repertoire_data(data_dir=None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    return Path(__file__).resolve().parents[1] / "data"


def sauvegarder_artefact(artefact: dict, data_dir=None) -> str:
    repertoire = repertoire_data(data_dir) / "modeles"
    repertoire.mkdir(parents=True, exist_ok=True)
    nom_fichier = f"{artefact['version']}.joblib"
    # joblib 1.4.2, la version épinglée du projet. Dans une tâche Airflow, dill
    # (importé par Airflow) patche le pickler Python pur utilisé par joblib :
    # l'artefact se relit alors dans Airflow, pas dans un venv sans dill.
    joblib.dump(artefact, repertoire / nom_fichier)
    # Seul le chemin relatif est stocké en base : il reste valide dans et hors conteneur.
    return f"modeles/{nom_fichier}"


def recharger_artefact(chemin_relatif: str, data_dir=None) -> dict:
    return joblib.load(repertoire_data(data_dir) / chemin_relatif)


def probabilites_modele(artefact: dict, df: pd.DataFrame) -> np.ndarray:
    X = artefact["pretraitement"].transform(construire_X(df))
    probabilites = artefact["modele"].predict_proba(X)[:, 1]
    calibrateur = artefact.get("calibrateur")
    if calibrateur is not None:
        probabilites = calibrateur.predict_proba(probabilites)
    return probabilites


def predire_clusters(artefact: dict, df: pd.DataFrame) -> np.ndarray:
    X = artefact["pretraitement"].transform(construire_X_profil(df))
    return artefact["modele"].predict(X)


def assurer_tables_ml(engine) -> None:
    chemin = Path(__file__).resolve().parents[1] / "sql" / "003_ml.sql"
    script = chemin.read_text(encoding="utf-8")
    with engine.begin() as conn:
        for instruction in script.split(";"):
            if instruction.strip():
                conn.exec_driver_sql(instruction)


def modele_actif(conn) -> dict | None:
    ligne = conn.execute(
        text(
            """
            SELECT m.modele_id, m.nom, m.version, e.f1, e.auc, e.brier
            FROM ml.modeles m
            LEFT JOIN ml.evaluations_modeles e
              ON e.modele_id = m.modele_id AND e.partition = 'validation'
            WHERE m.est_actif
            """
        )
    ).mappings().first()
    if ligne is None:
        return None
    metriques = None
    if ligne["f1"] is not None:
        metriques = {"f1": ligne["f1"], "auc": ligne["auc"], "brier": ligne["brier"]}
    return {
        "modele_id": ligne["modele_id"],
        "nom": ligne["nom"],
        "version": ligne["version"],
        "metriques_validation": metriques,
    }


def clustering_actif(conn) -> dict | None:
    ligne = conn.execute(
        text(
            "SELECT clustering_id, version, k, silhouette, chemin_artefact "
            "FROM ml.clusterings WHERE est_actif"
        )
    ).mappings().first()
    return dict(ligne) if ligne else None


def enregistrer_modele(conn, nom, version, famille, chemin_relatif, parametres) -> int:
    return conn.execute(
        text(
            """
            INSERT INTO ml.modeles (nom, version, famille, chemin_artefact, parametres)
            VALUES (:nom, :version, :famille, :chemin, CAST(:parametres AS jsonb))
            RETURNING modele_id
            """
        ),
        {
            "nom": nom,
            "version": version,
            "famille": famille,
            "chemin": chemin_relatif,
            "parametres": json.dumps(parametres, ensure_ascii=False),
        },
    ).scalar_one()


def enregistrer_evaluation(conn, modele_id: int, partition: str, metriques: dict) -> None:
    conn.execute(
        text(
            """
            INSERT INTO ml.evaluations_modeles
                (modele_id, partition, effectif, accuracy, precision, rappel, f1, auc, brier,
                 matrice_confusion)
            VALUES
                (:modele_id, :partition, :effectif, :accuracy, :precision, :rappel, :f1, :auc,
                 :brier, CAST(:matrice AS jsonb))
            """
        ),
        {
            "modele_id": modele_id,
            "partition": partition,
            "effectif": metriques["effectif"],
            "accuracy": metriques["accuracy"],
            "precision": metriques["precision"],
            "rappel": metriques["rappel"],
            "f1": metriques["f1"],
            "auc": metriques["auc"],
            "brier": metriques["brier"],
            "matrice": json.dumps(metriques["matrice_confusion"]),
        },
    )


def enregistrer_evaluations_groupes(conn, modele_id: int, partition: str, lignes: list[dict]) -> None:
    for ligne in lignes:
        conn.execute(
            text(
                """
                INSERT INTO ml.evaluations_groupes
                    (modele_id, partition, groupe_type, groupe_valeur, effectif,
                     accuracy, precision, rappel, f1, auc, brier)
                VALUES
                    (:modele_id, :partition, :groupe_type, :groupe_valeur, :effectif,
                     :accuracy, :precision, :rappel, :f1, :auc, :brier)
                """
            ),
            {
                "modele_id": modele_id,
                "partition": partition,
                "groupe_type": ligne["groupe_type"],
                "groupe_valeur": ligne["groupe_valeur"],
                "effectif": ligne["effectif"],
                "accuracy": ligne["accuracy"],
                "precision": ligne["precision"],
                "rappel": ligne["rappel"],
                "f1": ligne["f1"],
                "auc": ligne["auc"],
                "brier": ligne["brier"],
            },
        )


def enregistrer_calibration(conn, modele_id: int, partition: str, bins: list[dict], ajuste: bool) -> None:
    for b in bins:
        conn.execute(
            text(
                """
                INSERT INTO ml.calibration_modeles
                    (modele_id, partition, bin_id, borne_inf, borne_sup, effectif,
                     probabilite_moyenne, taux_observe, ajuste_sur_cette_partition)
                VALUES
                    (:modele_id, :partition, :bin_id, :borne_inf, :borne_sup, :effectif,
                     :probabilite_moyenne, :taux_observe, :ajuste)
                """
            ),
            {
                "modele_id": modele_id,
                "partition": partition,
                "bin_id": b["bin_id"],
                "borne_inf": b["borne_inf"],
                "borne_sup": b["borne_sup"],
                "effectif": b["effectif"],
                "probabilite_moyenne": b["probabilite_moyenne"],
                "taux_observe": b["taux_observe"],
                "ajuste": ajuste,
            },
        )


def activer_modele(conn, modele_id: int) -> None:
    conn.execute(text("UPDATE ml.modeles SET est_actif = false WHERE est_actif"))
    conn.execute(
        text("UPDATE ml.modeles SET est_actif = true WHERE modele_id = :id"), {"id": modele_id}
    )


def enregistrer_clustering(conn, version, k, silhouette, chemin_relatif, features) -> int:
    return conn.execute(
        text(
            """
            INSERT INTO ml.clusterings (version, k, silhouette, chemin_artefact, features)
            VALUES (:version, :k, :silhouette, :chemin, CAST(:features AS jsonb))
            RETURNING clustering_id
            """
        ),
        {
            "version": version,
            "k": k,
            "silhouette": silhouette,
            "chemin": chemin_relatif,
            "features": json.dumps(features, ensure_ascii=False),
        },
    ).scalar_one()


def enregistrer_evaluations_clusters(conn, clustering_id: int, silhouettes: dict) -> None:
    for k, silhouette in silhouettes.items():
        conn.execute(
            text(
                "INSERT INTO ml.evaluations_clusters (clustering_id, k, silhouette) "
                "VALUES (:clustering_id, :k, :silhouette)"
            ),
            {"clustering_id": clustering_id, "k": k, "silhouette": silhouette},
        )


def enregistrer_profils_clusters(conn, clustering_id: int, clusters: list[dict]) -> None:
    for c in clusters:
        conn.execute(
            text(
                """
                INSERT INTO ml.profils_clusters
                    (clustering_id, cluster_id, nom, description, effectif, centre)
                VALUES
                    (:clustering_id, :cluster_id, :nom, :description, :effectif,
                     CAST(:centre AS jsonb))
                """
            ),
            {
                "clustering_id": clustering_id,
                "cluster_id": c["cluster_id"],
                "nom": c["nom"],
                "description": c["description"],
                "effectif": c["effectif"],
                "centre": json.dumps(c["centre"], ensure_ascii=False),
            },
        )


def activer_clustering(conn, clustering_id: int) -> None:
    conn.execute(text("UPDATE ml.clusterings SET est_actif = false WHERE est_actif"))
    conn.execute(
        text("UPDATE ml.clusterings SET est_actif = true WHERE clustering_id = :id"),
        {"id": clustering_id},
    )


def entrainer_et_evaluer(engine, data_dir=None) -> dict:
    assurer_tables_ml(engine)
    with engine.connect() as conn:
        actif = modele_actif(conn)

    train = charger_admission(engine, "train")
    validation = charger_admission(engine, "validation")
    test = charger_admission(engine, "test")
    y_validation = construire_y(validation)

    candidats = entrainer_candidats(train, validation)

    # Le choix du vainqueur ne lit que les métriques de validation 2023.
    metriques_actif = actif["metriques_validation"] if actif else None
    if actif is not None and metriques_actif is None:
        # On ne remplace pas un modèle actif dont les métriques de validation manquent.
        vainqueur = None
    elif metriques_actif is None:
        vainqueur = meilleur_candidat(
            [{"nom": c["nom"], "metriques": c["metriques_validation"]} for c in candidats]
        )["nom"]
    else:
        eligibles = [
            c for c in candidats if remplace_actif(metriques_actif, c["metriques_validation"])
        ]
        vainqueur = None
        if eligibles:
            vainqueur = meilleur_candidat(
                [{"nom": c["nom"], "metriques": c["metriques_validation"]} for c in eligibles]
            )["nom"]

    # Tous les candidats sont calibrés sur 2023 puis évalués sur 2024. Ces
    # résultats de test sont enregistrés mais n'entrent pas dans le choix.
    for c in candidats:
        c["evaluation_test"] = calibrer_et_evaluer_test(c, y_validation, test)

    lot = horodatage_version()
    with engine.begin() as conn:
        for c in candidats:
            version = f"{lot}-{c['nom']}"
            est_vainqueur = c["nom"] == vainqueur
            evaluation_test = c["evaluation_test"]
            artefact = {
                "nom": c["nom"],
                "version": version,
                "famille": c["famille"],
                "pretraitement": c["pretraitement"],
                "modele": c["modele"],
                "calibrateur": evaluation_test["calibrateur"],
                "features": list(FEATURES_ADMISSION),
                "metadonnees": {
                    "graine": GRAINE,
                    "seuil": SEUIL,
                    "date_entrainement": datetime.now(timezone.utc).isoformat(),
                    "partition_entrainement": "train (2019-2022)",
                    "partition_calibration": "validation (2023)",
                    "partition_test": "test (2024)",
                    "calibration": "platt_sur_2023",
                    "sklearn": sklearn.__version__,
                    "pandas": pd.__version__,
                },
            }
            chemin = sauvegarder_artefact(artefact, data_dir)
            modele_id = enregistrer_modele(
                conn, c["nom"], version, c["famille"], chemin, c["parametres"]
            )
            enregistrer_evaluation(conn, modele_id, "validation", c["metriques_validation"])
            enregistrer_evaluations_groupes(conn, modele_id, "validation", c["groupes_validation"])
            enregistrer_evaluation(conn, modele_id, "test", evaluation_test["metriques_test"])
            enregistrer_evaluations_groupes(conn, modele_id, "test", evaluation_test["groupes_test"])
            enregistrer_calibration(conn, modele_id, "test", evaluation_test["bins_test"], False)
            # Bins 2023 calculés sur les lignes qui ont ajusté le calibrateur : signalé en base.
            enregistrer_calibration(conn, modele_id, "validation", evaluation_test["bins_validation"], True)
            if est_vainqueur:
                activer_modele(conn, modele_id)

    return {
        "modele_actif_avant": actif["nom"] if actif else None,
        "vainqueur": vainqueur,
        "validation": {c["nom"]: c["metriques_validation"] for c in candidats},
        "test": {c["nom"]: c["evaluation_test"]["metriques_test"] for c in candidats},
    }


def comparer_k(X: np.ndarray, ks=KS_CLUSTERING, taille_echantillon: int = TAILLE_ECHANTILLON_SILHOUETTE, graine: int = GRAINE) -> dict:
    # Échantillon déterministe ; le SQL trie les lignes pour garantir le même tirage.
    rng = np.random.RandomState(graine)
    taille = min(taille_echantillon, len(X))
    indices = np.sort(rng.choice(len(X), size=taille, replace=False))
    X_echantillon = X[indices]
    silhouettes = {}
    for k in ks:
        etiquettes = KMeans(n_clusters=k, n_init=10, random_state=graine).fit_predict(X_echantillon)
        silhouettes[k] = float(silhouette_score(X_echantillon, etiquettes))
        print(f"k={k} : silhouette = {silhouettes[k]:.4f}")
    return silhouettes


def choisir_k(silhouettes: dict) -> int:
    # Meilleur silhouette ; à égalité, le plus petit k.
    return max(silhouettes, key=lambda k: (silhouettes[k], -k))


def decrire_cluster(centre: dict, reference: dict, cluster_id: int, effectif: int) -> dict:
    ratios = {f: centre[f] / reference[f] if reference[f] else 1.0 for f in FEATURES_PROFIL}
    if ratios["note_bac"] >= 1.1:
        qualite = "solides"
    elif ratios["note_bac"] <= 0.9:
        qualite = "fragiles"
    else:
        qualite = "dans la moyenne"
    if ratios["nb_sessions_terminees"] >= 1.25:
        assiduite = "très entraînés"
    elif ratios["nb_sessions_terminees"] <= 0.75:
        assiduite = "peu entraînés"
    else:
        assiduite = "régulièrement entraînés"
    plus_faible = min(FEATURES_PROFIL, key=lambda f: ratios[f])
    details = ", ".join(f"{LIBELLES_PROFIL[f]} {centre[f]:.2f}" for f in FEATURES_PROFIL)
    reperes = ", ".join(f"{LIBELLES_PROFIL[f]} {reference[f]:.2f}" for f in FEATURES_PROFIL)
    description = (
        f"{effectif} candidats. Moyennes du cluster : {details}. "
        f"Moyennes de tout le train : {reperes}. "
        f"Point à travailler en priorité : {LIBELLES_PROFIL[plus_faible]}, "
        f"à {ratios[plus_faible]:.2f} fois la moyenne du train."
    )
    return {
        "cluster_id": cluster_id,
        "nom": f"Cluster {cluster_id} : dossiers {qualite}, candidats {assiduite}",
        "description": description,
        "effectif": int(effectif),
        "centre": {f: float(centre[f]) for f in FEATURES_PROFIL},
    }


def clusterer_profil(train: pd.DataFrame, ks=KS_CLUSTERING) -> dict:
    X = construire_X_profil(train)
    pretraitement = construire_pretraitement_profil()
    # Ajustement (imputation, scaling) sur le train uniquement.
    X_prepare = pretraitement.fit_transform(X)
    silhouettes = comparer_k(X_prepare, ks=ks)
    k = choisir_k(silhouettes)
    # Le k retenu est réajusté sur tout le train.
    modele = KMeans(n_clusters=k, n_init=10, random_state=GRAINE).fit(X_prepare)
    etiquettes = modele.labels_
    centres = pretraitement.named_steps["scaling"].inverse_transform(modele.cluster_centers_)
    X_impute = pretraitement.named_steps["imputation"].transform(X)
    reference = {f: float(X_impute[:, i].mean()) for i, f in enumerate(FEATURES_PROFIL)}
    effectifs = pd.Series(etiquettes).value_counts()
    clusters = [
        decrire_cluster(
            {f: float(centres[cid, i]) for i, f in enumerate(FEATURES_PROFIL)},
            reference,
            cid,
            int(effectifs.get(cid, 0)),
        )
        for cid in range(k)
    ]
    version = f"{horodatage_version()}-kmeans-k{k}"
    artefact = {
        "version": version,
        "k": k,
        "silhouette": silhouettes[k],
        "pretraitement": pretraitement,
        "modele": modele,
        "features": list(FEATURES_PROFIL),
        "clusters": clusters,
        "metadonnees": {
            "graine": GRAINE,
            "date_entrainement": datetime.now(timezone.utc).isoformat(),
            "partition_entrainement": "train (2019-2022)",
            "taille_echantillon_silhouette": min(TAILLE_ECHANTILLON_SILHOUETTE, len(X_prepare)),
            "silhouettes_par_k": {str(kk): vv for kk, vv in silhouettes.items()},
            "sklearn": sklearn.__version__,
        },
    }
    return {
        "version": version,
        "k": k,
        "silhouettes": silhouettes,
        "clusters": clusters,
        "etiquettes": etiquettes,
        "artefact": artefact,
    }


def doit_activer_clustering(actif: dict | None, silhouette_nouveau: float) -> bool:
    # Sans clustering actif, le nouveau devient actif. Sinon il faut une
    # silhouette strictement meilleure ; un actif sans silhouette est conservé.
    if actif is None:
        return True
    silhouette_active = actif.get("silhouette")
    if silhouette_active is None:
        return False
    # Les réductions BLAS varient parfois de quelques 1e-10 entre deux runs.
    return silhouette_nouveau > silhouette_active + TOLERANCE_SILHOUETTE


def entrainer_clustering(engine, data_dir=None) -> dict:
    assurer_tables_ml(engine)
    with engine.connect() as conn:
        actif = clustering_actif(conn)
    train = charger_profils(engine, "train")
    resultat = clusterer_profil(train)
    chemin = sauvegarder_artefact(resultat["artefact"], data_dir)
    silhouette_nouveau = resultat["silhouettes"][resultat["k"]]
    activation = doit_activer_clustering(actif, silhouette_nouveau)
    with engine.begin() as conn:
        clustering_id = enregistrer_clustering(
            conn,
            resultat["version"],
            resultat["k"],
            silhouette_nouveau,
            chemin,
            list(FEATURES_PROFIL),
        )
        enregistrer_evaluations_clusters(conn, clustering_id, resultat["silhouettes"])
        enregistrer_profils_clusters(conn, clustering_id, resultat["clusters"])
        if activation:
            activer_clustering(conn, clustering_id)
    return {
        "version": resultat["version"],
        "k": resultat["k"],
        "silhouettes": resultat["silhouettes"],
        "clusters": resultat["clusters"],
        "clustering_actif_avant": actif["version"] if actif else None,
        "active": activation,
    }
