import os
import sys
import tempfile
from pathlib import Path

# Isolated, offline settings for every test run.
_tmp = tempfile.mkdtemp(prefix="rag-test-")
os.environ.update({
    "DATA_DIR": _tmp, "DATABASE_URL": f"sqlite:///{Path(_tmp, 'test.db').as_posix()}",
    "USE_INNGEST": "0", "INTERNAL_API_KEY": "test-key", "QDRANT_URL": "", "S3_BUCKET": "",
    "ANTHROPIC_API_KEY": "", "CHAT_MODEL": "anthropic:claude-haiku-5-5", "USE_RERANK": "0",
})
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
