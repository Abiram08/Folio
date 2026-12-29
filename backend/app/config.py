"""All settings in one place, read from the environment (.env locally, host secrets in production)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


ENV = os.getenv("APP_ENV", "development")  # "production" turns on strict checks

# Security: the Next.js server is the only caller. It sends this key and the signed-in user's id.
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY", "dev-internal-key")
PUBLIC_USER_ID = "public"  # sample documents every user can search

# Storage. Local disk by default; set S3_BUCKET (Cloudflare R2, AWS S3, MinIO) in production.
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", DATA_DIR / "cache"))  # local scratch copies of PDFs
S3_BUCKET = os.getenv("S3_BUCKET", "")
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "")  # R2: https://<account>.r2.cloudflarestorage.com
S3_ACCESS_KEY_ID = os.getenv("S3_ACCESS_KEY_ID", "")
S3_SECRET_ACCESS_KEY = os.getenv("S3_SECRET_ACCESS_KEY", "")
S3_REGION = os.getenv("S3_REGION", "auto")

# Metadata database: documents, usage and query logs. SQLite locally, Postgres (Neon) in production.
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'app.db').as_posix()}")

# Vector store. Local folder by default (one process only); set QDRANT_URL for a server or Qdrant Cloud.
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_PATH = DATA_DIR / "qdrant"
COLLECTION = os.getenv("QDRANT_COLLECTION", "pdf_chunks")

for _d in (DATA_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Models
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # both run as ONNX exports: see app/models.py
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR") or None  # where the ONNX models are downloaded
ONNX_THREADS = int(os.getenv("ONNX_THREADS", "0")) or None  # 0: let ONNX Runtime decide
CHAT_MODEL = os.getenv("CHAT_MODEL", "anthropic:claude-haiku-5-5")
VISION_MODEL = os.getenv("VISION_MODEL", CHAT_MODEL)
# Model used when a visitor brings their own Anthropic key (it bills their account, not ours).
BYOK_MODEL = os.getenv("BYOK_MODEL", "anthropic:claude-haiku-5-5")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "8000"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

# USD per million tokens (input, output), for cost tracking. Update when prices change.
MODEL_PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

# Chunking and OCR
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
OCR_MIN_CHARS = 50
OCR_DPI = 300
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")

# Retrieval switches (keep each only if the eval shows it helps)
TOP_K = 5
CANDIDATES = 20
USE_HYBRID = _bool("USE_HYBRID", True)
# Keyword results join the fusion only when BM25's best hit beats its runner-up by this factor.
# Tuned on one generated handbook, confirmed on another (eval/retrieval_benchmark.py).
KEYWORD_CONFIDENCE = float(os.getenv("KEYWORD_CONFIDENCE", "1.25"))
USE_RERANK = _bool("USE_RERANK", True)
USE_PARENT_PAGES = _bool("USE_PARENT_PAGES", True)
MAX_PARENT_PAGES = 3
USE_RETRY = _bool("USE_RETRY", True)

# Pictures
MAX_VISION_PAGES = int(os.getenv("MAX_VISION_PAGES", "5"))
MIN_IMAGE_AREA = 0.05
SCAN_IMAGE_AREA = 0.7
MIN_PATH_OBJECTS = 40

# Limits per user (the demo is public, so cost is capped)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_PAGES_PER_PDF = int(os.getenv("MAX_PAGES_PER_PDF", "50"))
MAX_DOCS_PER_USER = int(os.getenv("MAX_DOCS_PER_USER", "5"))
MAX_QUESTIONS_PER_DAY = int(os.getenv("MAX_QUESTIONS_PER_DAY", "50"))
MAX_QUESTIONS_PER_DAY_OWN_KEY = int(os.getenv("MAX_QUESTIONS_PER_DAY_OWN_KEY", "300"))

# Short-window rate limits (requests per window, per signed-in user and per client IP)
RATE_CHAT_PER_MIN_USER = int(os.getenv("RATE_CHAT_PER_MIN_USER", "8"))
RATE_CHAT_PER_MIN_IP = int(os.getenv("RATE_CHAT_PER_MIN_IP", "20"))
RATE_UPLOADS_PER_HOUR_USER = int(os.getenv("RATE_UPLOADS_PER_HOUR_USER", "10"))
RATE_UPLOADS_PER_HOUR_IP = int(os.getenv("RATE_UPLOADS_PER_HOUR_IP", "20"))
RATE_PAGES_PER_MIN_USER = int(os.getenv("RATE_PAGES_PER_MIN_USER", "120"))

# Upload eval/sample.pdf as a public document at startup if none exists (hosts with no persistent disk)
SEED_SAMPLE = _bool("SEED_SAMPLE", False)
MAX_OCR_PAGES = int(os.getenv("MAX_OCR_PAGES", "20"))

# PDFs indexed at the same time when ingestion runs inside the API (no Inngest)
INGEST_CONCURRENCY = int(os.getenv("INGEST_CONCURRENCY", "1"))

# Inngest
USE_INNGEST = _bool("USE_INNGEST", True)
FAIL_EMBED_ONCE = _bool("FAIL_EMBED_ONCE", False)

# Not an assert: python -O strips asserts, and this check must always run.
if ENV == "production" and INTERNAL_API_KEY == "dev-internal-key":
    raise RuntimeError("Set INTERNAL_API_KEY in production")
