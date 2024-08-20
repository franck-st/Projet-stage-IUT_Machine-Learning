import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

API_URL = "https://archive.ics.uci.edu/api/dataset?id=697"
DOI_ATTENDU = "10.24432/C5MC89"
LICENCE_ATTENDUE = "Creative Commons Attribution 4.0 International"


def lire_url(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def metadonnees_uci() -> dict:
    return json.loads(lire_url(API_URL))["data"]


def verifier_licence_uci() -> dict:
    metadata = metadonnees_uci()
    if metadata["dataset_doi"] != DOI_ATTENDU:
        raise RuntimeError("Le DOI UCI a changé : vérification humaine nécessaire.")
    if int(metadata["year_of_dataset_creation"]) > 2024:
        raise RuntimeError("Le jeu public est postérieur à la période du projet.")
    page = lire_url(metadata["repository_url"]).decode("utf-8")
    if LICENCE_ATTENDUE not in page or "CC BY 4.0" not in page:
        raise RuntimeError("La licence CC BY 4.0 n’est plus confirmée par UCI.")
    return metadata


def telecharger_uci(sortie: Path) -> Path:
    metadata = verifier_licence_uci()
    sortie.mkdir(parents=True, exist_ok=True)
    destination = sortie / "uci_students.csv"
    with urlopen(metadata["data_url"], timeout=60) as response:
        with destination.open("wb") as fichier:
            shutil.copyfileobj(response, fichier)

    donnees = pd.read_csv(destination, encoding="utf-8-sig")
    if donnees.shape != (4424, 37) or "Target" not in donnees:
        raise RuntimeError(f"Format UCI inattendu : {donnees.shape}")

    empreinte = hashlib.sha256(destination.read_bytes()).hexdigest()
    print(f"UCI 697 - {metadata['name']}")
    print(f"Création : {metadata['year_of_dataset_creation']} ; mise à jour : {metadata['last_updated']}")
    print(f"DOI : {metadata['dataset_doi']} ; licence : CC BY 4.0")
    print(f"SHA-256 : {empreinte}")
    return destination


def evaluer_modele_uci(chemin: Path) -> dict:
    donnees = pd.read_csv(chemin, encoding="utf-8-sig")
    cible = donnees["Target"].eq("Graduate").astype(int)
    variables = donnees.drop(columns=["Target", "Gender", "Nacionality"])

    categorielles = [c for c in variables if variables[c].nunique(dropna=False) <= 30]
    numeriques = [c for c in variables if c not in categorielles]
    pretraitement = ColumnTransformer(
        [
            (
                "categories",
                Pipeline(
                    [
                        ("imputation", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorielles,
            ),
            (
                "nombres",
                Pipeline(
                    [
                        ("imputation", SimpleImputer(strategy="median")),
                        ("echelle", StandardScaler()),
                    ]
                ),
                numeriques,
            ),
        ]
    )
    modele = Pipeline(
        [
            ("preparation", pretraitement),
            ("regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    x_train, x_test, y_train, y_test = train_test_split(
        variables,
        cible,
        test_size=0.2,
        random_state=42,
        stratify=cible,
    )
    modele.fit(x_train, y_train)
    predictions = modele.predict(x_test)
    probabilites = modele.predict_proba(x_test)[:, 1]

    return {
        "lignes": len(donnees),
        "nb_variables": variables.shape[1],
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "auc": roc_auc_score(y_test, probabilites),
        "brier": brier_score_loss(y_test, probabilites),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sortie", type=Path, default=Path("data/externe"))
    args = parser.parse_args()
    chemin = telecharger_uci(args.sortie)
    print(json.dumps(evaluer_modele_uci(chemin), indent=2))


if __name__ == "__main__":
    main()
