# Projet Data & ML - IUT de Douala

Ce dépôt contient le générateur de données, l'ETL Airflow, les datasets temporels, les modèles Scikit-learn, les tables PostgreSQL et un rapport Streamlit en lecture seule. Il n'y a ni interface candidat, ni API, ni déploiement officiel.

## Lancer la démo

Prérequis : Docker, Bash (Git Bash sous Windows) et Python 3.11 pour créer le `.env` initial. Les ports sont locaux uniquement.

```bash
bash scripts/demo.sh
```

La commande construit les images, crée les secrets locaux et génère les exports absents avant les quatre DAG. Validée sur une copie neuve puis relancée sans doublon : 180 000 candidatures, 30 000 chances, 180 000 profils et 90 000 recommandations actives.

- Airflow : http://127.0.0.1:8080 (identifiants dans `.env`)
- Rapport : http://127.0.0.1:8501
- Contrôle du socle : `bash scripts/verify_socle.sh`

## Architecture

```text
CSV/XLSX → Airflow : brut → nettoye → pret_analyse
         → datasets temporels → Scikit-learn → tables ml
         → Streamlit, qui lit uniquement PostgreSQL
```

Les quatre DAG séparent candidatures, sessions, préparation et entraînement/publication.

## Versions figées

Python 3.11 · Airflow 2.9.2 · PostgreSQL 16.3 · pandas 2.1.4 · NumPy 1.26.4 · SciPy 1.14.0
Scikit-learn 1.5.0 · joblib 1.4.2 · SQLAlchemy 1.4.52 · psycopg2-binary 2.9.9 · openpyxl 3.1.5
Streamlit 1.35.0 · Plotly 5.23.0 · pytest 7.4.4 · Docker Compose

## Résultats mesurés

Entraînement 2019-2022, validation/calibration 2023, test 2024. Probabilités calibrées sur le test :

| Modèle | F1 | AUC | Brier |
|---|---:|---:|---:|
| Référence naïve | 0.0000 | 0.5000 | 0.0937 |
| Régression logistique | 0.8830 | 0.9937 | 0.0179 |
| Arbres (HistGradientBoosting) | **0.9228** | **0.9976** | **0.0117** |

Le clustering retient `k=2` (silhouette 0.2548) et décrit deux profils.

## Tests et limites

Les **110 tests** passent dans un venv neuf avec les versions épinglées (`110 passed in 106.19s`). Les données, artefacts et `.env` restent ignorés par Git.

Les fourchettes sont indicatives, pas des intervalles de confiance garantis. Le catalogue et la cible sont synthétiques ; les recommandations se concentrent sur quelques formations avec ce jeu. Un artefact joblib écrit par Airflow peut demander `dill` dans un autre environnement.
