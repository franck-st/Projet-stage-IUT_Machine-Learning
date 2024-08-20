FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY streamlit/requirements.txt streamlit/constraints-period.txt /tmp/
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://raw.githubusercontent.com/apache/airflow/constraints-2.9.2/constraints-3.11.txt', '/tmp/constraints-airflow.txt')" \
    && pip install --no-cache-dir \
      --constraint /tmp/constraints-airflow.txt \
      --constraint /tmp/constraints-period.txt \
      -r /tmp/requirements.txt \
    && pip check \
    && useradd --create-home --uid 10001 appuser

USER appuser
COPY --chown=appuser:appuser streamlit/app.py /app/app.py
COPY --chown=appuser:appuser streamlit/.streamlit /app/.streamlit

EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --retries=12 --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
