# ToolScout shortlisting API (Member 2 dense retriever + BM25 fallback), CPU-only.
# Build from the REPO ROOT:  docker build -f deploy/Dockerfile -t toolscout .
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
    HF_HOME=/app/.hf \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1

WORKDIR /app
COPY deploy/requirements.txt deploy/requirements.txt
RUN pip install --no-cache-dir -r deploy/requirements.txt

COPY . .

# Use the fine-tuned model if you copied it into models/, otherwise the public BGE-small.
ARG MODEL_PATH=models/bge_small_ft_s2
ARG MODEL_TEXT_MODE=full
ARG MODEL_QUERY_PREFIX=none
ENV MODEL_PATH=${MODEL_PATH} MODEL_TEXT_MODE=${MODEL_TEXT_MODE} MODEL_QUERY_PREFIX=${MODEL_QUERY_PREFIX}

# Download the model and encode all tools now, so cold starts take seconds, not minutes.
RUN python -m deploy.precompute

RUN useradd -m app
USER app
EXPOSE 8080
# Cloud Run / most PaaS inject $PORT.
CMD ["sh", "-c", "uvicorn deploy.app.service:app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WORKERS:-1}"]
