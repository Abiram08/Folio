"""Upload sample PDFs as public documents that every visitor can search.

    python scripts/seed_samples.py eval/sample.pdf [more.pdf ...]

Uses API_URL and INTERNAL_API_KEY from the environment.
"""
import os
import sys
from pathlib import Path

import requests

API = os.getenv("API_URL", "http://127.0.0.1:8000")
HEADERS = {"x-internal-key": os.getenv("INTERNAL_API_KEY", "dev-internal-key"), "x-user-id": "public"}

paths = sys.argv[1:] or [str(Path(__file__).resolve().parent.parent / "eval" / "sample.pdf")]
for p in paths:
    with open(p, "rb") as f:
        r = requests.post(f"{API}/v1/documents", headers=HEADERS, timeout=120,
                          files={"file": (Path(p).name, f, "application/pdf")})
    r.raise_for_status()
    d = r.json()
    print(f"{Path(p).name}: {d['state']} ({'already there' if d.get('duplicate') else d['doc_id']})")
