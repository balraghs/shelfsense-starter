# ShelfSense forecasting API image.
# Build:  python scripts/train_local.py && docker build -t shelfsense-api:1.1.0 .
# Run:    docker run -p 8000:8000 -e SHELFSENSE_API_KEY=change-me shelfsense-api:1.1.0
FROM python:3.11-slim

WORKDIR /app

# 1. Dependencies first, so this layer is cached when only code changes.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# 2. Code and the trained model artifact.
COPY src/ src/
COPY serve/ serve/
COPY artifacts/ artifacts/

# 3. Configuration through environment variables (secrets are passed at run time, not baked in).
ENV PYTHONPATH=/app/src \
    MODEL_PATH=/app/artifacts/model.joblib \
    HISTORY_PATH=/app/artifacts/recent_sales.csv

# 4. Do not run as root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
