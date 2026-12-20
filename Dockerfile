# Slim Python base for the Order Intelligence API
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached when only the code changes.
# The extra index gives the CPU-only PyTorch build (the default Linux wheel pulls in CUDA, several GB).
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Code, models, prompts and the data files the feature code reads (restaurants.csv).
COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY models/ models/
COPY prompts/ prompts/
COPY experiments/experiment_log.csv experiments/experiment_log.csv
COPY data/ data/

ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
