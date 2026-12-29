# Folio API: FastAPI + LangGraph. Stateless with Postgres, Qdrant and S3/R2 set; otherwise it keeps
# everything under /tmp/rag (fine for a free demo host such as Render, wiped on restart).
# No PyTorch: the models run on ONNX Runtime, and the API fits in 512 MB (see app/models.py).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf MODEL_CACHE_DIR=/opt/models DATA_DIR=/tmp/rag CACHE_DIR=/tmp/rag/cache APP_ENV=production \
    MALLOC_ARENA_MAX=2 OMP_THREAD_LIMIT=1

# HTTPS mirror: some networks block plain-HTTP package downloads.
RUN sed -i "s|http://deb.debian.org|https://deb.debian.org|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y -o Acquire::Retries=5 --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the ONNX embedding and reranking models into the image, so cold starts don't download them.
# Only the files the download needs are copied first, so code changes don't re-download the models.
COPY app/__init__.py app/config.py app/models.py ./app/
RUN APP_ENV=build python -m app.models

# Never reach out to Hugging Face at runtime: the models above are all it needs.
ENV HF_HUB_OFFLINE=1
COPY app ./app
# The sample PDF, seeded as a public document at startup when SEED_SAMPLE=1 (hosts with no disk).
COPY eval/sample.pdf ./eval/sample.pdf
RUN useradd -m appuser && mkdir -p /tmp/rag && chown -R appuser /tmp/rag /opt/models
USER appuser

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers"]
