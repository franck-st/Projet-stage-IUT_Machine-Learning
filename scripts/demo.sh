#!/usr/bin/env bash
set -euo pipefail

export MSYS_NO_PATHCONV=1
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) ROOT_DOCKER=$(cygpath -m "$ROOT") ;;
  *) ROOT_DOCKER="$ROOT" ;;
esac

if [ ! -f "$ROOT/.env" ]; then
  echo "Création d’un .env local avec des secrets aléatoires."
  PYTHON_BIN=${PYTHON_BIN:-python}
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then PYTHON_BIN=python3; fi
  "$PYTHON_BIN" - "$ROOT_DOCKER" <<'PY'
import base64
import os
from pathlib import Path
import secrets
import sys

root = Path(sys.argv[1])
remplacements = {
    "POSTGRES_PASSWORD": secrets.token_urlsafe(24),
    "AIRFLOW_FERNET_KEY": base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii"),
    "AIRFLOW_WEBSERVER_SECRET_KEY": secrets.token_hex(32),
    "AIRFLOW_ADMIN_PASSWORD": secrets.token_urlsafe(18),
}
if sys.platform.startswith("linux"):
    remplacements["AIRFLOW_UID"] = str(os.getuid())
lignes = []
for ligne in (root / ".env.example").read_text(encoding="utf-8").splitlines():
    if "=" in ligne and not ligne.startswith("#"):
        cle = ligne.split("=", 1)[0]
        if cle in remplacements:
            ligne = f"{cle}={remplacements[cle]}"
    lignes.append(ligne)
(root / ".env").write_text("\n".join(lignes) + "\n", encoding="utf-8")
PY
fi

if grep -q 'change-me' "$ROOT/.env"; then
  echo "Des valeurs change-me restent dans .env. Remplace-les ou supprime ce fichier pour le régénérer."
  exit 1
fi

set -a
source "$ROOT/.env"
set +a
compose=(docker compose --project-directory "$ROOT_DOCKER" -f "$ROOT_DOCKER/docker-compose.yml")

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker est nécessaire."
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  echo "Le daemon Docker ne répond pas."
  exit 1
fi

attendre_http() {
  local url=$1
  local nom=$2
  for _ in $(seq 1 60); do
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      echo "$nom prêt."
      return 0
    fi
    sleep 2
  done
  echo "$nom ne répond pas sur $url."
  return 1
}

echo "Construction des images locales."
"${compose[@]}" build airflow-init airflow-webserver airflow-scheduler streamlit
"${compose[@]}" up -d postgres
for _ in $(seq 1 60); do
  if "${compose[@]}" exec -T postgres pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
"${compose[@]}" exec -T postgres pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB"
"${compose[@]}" run --rm airflow-init
"${compose[@]}" up -d airflow-webserver airflow-scheduler streamlit
attendre_http "http://127.0.0.1:${AIRFLOW_PORT:-8080}/health" "Airflow"
attendre_http "http://127.0.0.1:${STREAMLIT_PORT:-8501}/_stcore/health" "Streamlit"

donnees_pretes=1
for annee in 2019 2020 2021 2022 2023 2024; do
  if [ ! -f "$ROOT/data/entree/formations_${annee}.csv" ] || \
     [ ! -f "$ROOT/data/entree/candidatures_${annee}.csv" ] || \
     [ ! -f "$ROOT/data/entree/sessions_${annee}.xlsx" ]; then
    donnees_pretes=0
  fi
done
if [ "$donnees_pretes" -eq 0 ]; then
  if [ -n "$(find "$ROOT/data/entree" -maxdepth 1 -type f -print -quit 2>/dev/null)" ]; then
    echo "Les exports dans data/entree sont incomplets. Complète-les ou déplace ce dossier avant de relancer."
    exit 1
  fi
  echo "Génération des six années synthétiques."
  "${compose[@]}" exec -T airflow-scheduler python -m src.generateur_donnees \
    --annees 2019 2020 2021 2022 2023 2024 \
    --candidatures-par-an 30000 --graine 42 \
    --sortie /opt/airflow/data/entree --format-fichiers mixte
fi

for dag in ingestion_candidatures ingestion_entrainements preparation_datasets entrainement_evaluation; do
  echo "Exécution du DAG $dag."
  "${compose[@]}" exec -T airflow-scheduler airflow dags test "$dag" 2024-01-01
done

"${compose[@]}" exec -T postgres bash -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -c "SELECT COUNT(*) AS candidatures FROM nettoye.candidatures;" -c "SELECT COUNT(*) AS chances FROM ml.chances_admission;" -c "SELECT COUNT(*) AS profils FROM ml.profils_candidats;" -c "SELECT COUNT(*) AS recommandations_actives FROM ml.recommandations_formations WHERE est_conseille;"'

echo "Démo terminée."
echo "Airflow : http://127.0.0.1:${AIRFLOW_PORT:-8080}"
echo "Rapport : http://127.0.0.1:${STREAMLIT_PORT:-8501}"
