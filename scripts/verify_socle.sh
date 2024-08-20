#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ ! -f "$ROOT/.env" ]; then
  echo "Copier .env.example en .env et remplacer les secrets avant ce contrôle."
  exit 1
fi

set -a
source "$ROOT/.env"
set +a

compose=(docker compose --project-directory "$ROOT" -f "$ROOT/docker-compose.yml")

psql_project() {
  "${compose[@]}" exec -T postgres psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" "$@"
}

admin_count() {
  "${compose[@]}" exec -T -e ADMIN_USERNAME="$AIRFLOW_ADMIN_USERNAME" airflow-webserver python -c "
import json
import os
import subprocess
users = json.loads(subprocess.check_output(['airflow', 'users', 'list', '--output', 'json'], text=True))
print(sum(user['username'] == os.environ['ADMIN_USERNAME'] for user in users))
"
}

"${compose[@]}" config --quiet
echo "Compose : OK"

printf 'Airflow HTTP : '
curl -fsS --max-time 10 "http://127.0.0.1:${AIRFLOW_PORT}/health"
printf '\nStreamlit HTTP : '
curl -fsS --max-time 10 "http://127.0.0.1:${STREAMLIT_PORT}/_stcore/health"
printf '\n'

psql_project -c "SHOW server_version;"
schemas=$(psql_project -tA -c "SELECT COUNT(*) FROM information_schema.schemata WHERE schema_name IN ('brut','nettoye','pret_analyse','ml','qualite');" | tr -d '\r')
[ "$schemas" = "5" ]
echo "Schémas métier : $schemas/5"

controles=$(psql_project -tA -c "SELECT COUNT(*) FROM qualite.controles;" | tr -d '\r')
"${compose[@]}" exec -T -e EXPECTED_CONTROLES="$controles" streamlit python -c "
import os
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('app.py').run(timeout=30)
print('Streamlit exceptions :', len(at.exception))
print('Streamlit métrique :', at.metric[0].value)
assert len(at.exception) == 0
assert str(at.metric[0].value) == os.environ['EXPECTED_CONTROLES']
"

"${compose[@]}" exec -T airflow-webserver python -c "import airflow, sklearn; print('Airflow', airflow.__version__, '| Scikit-learn', sklearn.__version__)"
"${compose[@]}" exec -T streamlit python -c "import streamlit; print('Streamlit', streamlit.__version__)"

uid=$("${compose[@]}" exec -T airflow-webserver id -u | tr -d '\r')
[ "$uid" != "0" ]
echo "Utilisateur Airflow webserver : UID $uid"

admin_before=$(admin_count | tr -d '\r')
if init_output=$("${compose[@]}" run --rm airflow-init 2>&1); then
  printf '%s\n' "$init_output" | tail -4
else
  status=$?
  printf '%s\n' "$init_output" >&2
  exit "$status"
fi
admin_after=$(admin_count | tr -d '\r')
[ "$admin_before" = "$admin_after" ]
echo "Administrateurs avant/après relance : $admin_before/$admin_after"
echo "Vérification du socle : OK"
