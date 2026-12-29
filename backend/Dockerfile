# Folio API: FastAPI + LangGraph. Stateless with Postgres, Qdrant and S3/R2 set; otherwise it keeps
# everything under /tmp/rag (fine for a demo host like Hugging Face Spaces, wiped on restart).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf DATA_DIR=/tmp/rag CACHE_DIR=/tmp/rag/cache APP_ENV=production

RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA build.
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding and reranking models into the image, so cold starts don't download them.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY app ./app
# The sample PDF, seeded as a public document at startup when SEED_SAMPLE=1 (hosts with no disk).
COPY eval/sample.pdf ./eval/sample.pdf
RUN useradd -m appuser && mkdir -p /tmp/rag && chown -R appuser /tmp/rag /opt/hf
USER appuser

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers"]
