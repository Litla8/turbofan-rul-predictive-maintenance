# Turbofan RUL: dashboard + API image
# Build:  docker build -t turbofan-rul .
# Run:    docker compose up        (dashboard on :8501, API on :8000)
FROM python:3.11-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY configs/ configs/
COPY src/ src/
COPY app/ app/
# Trained artifacts and reports are copied in; raw data is mounted at runtime (see docker-compose.yml)
COPY models/ models/
COPY reports/metrics/ reports/metrics/

ENV PYTHONUNBUFFERED=1 RUL_SUBSET=FD001
EXPOSE 8501 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
