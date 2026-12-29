FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    KMP_DUPLICATE_LIB_OK=TRUE \
    OMP_NUM_THREADS=2

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY pyproject.toml run_pipeline.py /app/
COPY configs /app/configs
COPY src /app/src
COPY dashboard /app/dashboard
COPY models/artifacts /app/models/artifacts
RUN mkdir -p /app/data/raw /app/data/processed /app/data/mlflow /app/models/checkpoints

EXPOSE 5001 8501

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
