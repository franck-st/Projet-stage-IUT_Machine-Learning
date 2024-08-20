FROM apache/airflow:2.9.2-python3.11

COPY --chown=airflow:root airflow/requirements-airflow.txt airflow/requirements-ml.txt airflow/constraints-period.txt /tmp/
USER airflow
# La copie ML garde les contraintes officielles, sauf le pin openpyxl demandé.
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/apache/airflow/constraints-2.9.2/constraints-3.11.txt', '/tmp/constraints-airflow.txt')" \
    && pip install --no-cache-dir \
      --constraint /tmp/constraints-airflow.txt \
      -r /tmp/requirements-airflow.txt \
    && sed 's/^openpyxl==3\.1\.3$/openpyxl==3.1.5/' /tmp/constraints-airflow.txt > /tmp/constraints-ml.txt \
    && pip install --no-cache-dir \
      --constraint /tmp/constraints-ml.txt \
      --constraint /tmp/constraints-period.txt \
      -r /tmp/requirements-ml.txt \
    && pip check \
    && mkdir -p /opt/airflow/data /opt/airflow/logs
