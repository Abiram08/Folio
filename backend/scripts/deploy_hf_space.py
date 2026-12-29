"""Deploy the API to a Hugging Face Docker Space (free CPU tier: 2 vCPU, 16 GB RAM).

    pip install huggingface_hub
    HF_TOKEN=hf_... INTERNAL_API_KEY=... python scripts/deploy_hf_space.py [space-name]

HF_TOKEN needs write access. INTERNAL_API_KEY is the secret the Next.js server sends with every
request (RAG_INTERNAL_KEY on Vercel). Without ANTHROPIC_API_KEY the demo runs with no server key:
visitors get search-only answers, or bring their own key for written ones. Pass ANTHROPIC_API_KEY
in the environment to give the Space a key of its own.

The Space keeps everything under /tmp, so uploads are wiped when it restarts or sleeps (after 48 h
without visits); the sample PDF is re-indexed at every start. For persistence set DATABASE_URL,
QDRANT_URL and S3_* as Space secrets too (see DEPLOY.md).
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

BACKEND = Path(__file__).resolve().parent.parent
NAME = sys.argv[1] if len(sys.argv) > 1 else "folio-api"

README = """---
title: Folio API
emoji: 📄
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 8000
pinned: false
short_description: API for Folio, a PDF chatbot that cites its pages.
---

The backend of [Folio](https://github.com/Abiram08/Folio): FastAPI, LangGraph, hybrid search
and page citations. Every `/v1` route needs the internal key, so only the Folio website can call it.
`GET /health` shows its status.
"""

VARIABLES = {
    "APP_ENV": "production",
    "CHAT_MODEL": "anthropic:claude-haiku-5-5",
    "USE_INNGEST": "0",
    "SEED_SAMPLE": "1",
    "MAX_DOCS_PER_USER": "3",
    "MAX_PAGES_PER_PDF": "30",
    "MAX_QUESTIONS_PER_DAY": "30",
    "MAX_VISION_PAGES": "3",
}
SECRETS = ("INTERNAL_API_KEY", "ANTHROPIC_API_KEY", "DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY",
           "S3_BUCKET", "S3_ENDPOINT_URL", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY")


def main() -> None:
    token = os.environ["HF_TOKEN"]
    if not os.getenv("INTERNAL_API_KEY"):
        sys.exit("Set INTERNAL_API_KEY (a long random string; the same value goes on Vercel).")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    repo_id = f"{user}/{NAME}"

    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    for name in SECRETS:
        if os.getenv(name):
            api.add_space_secret(repo_id, name, os.environ[name])
    for name, value in VARIABLES.items():
        api.add_space_variable(repo_id, name, os.getenv(name, value))

    api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md", repo_id=repo_id,
                    repo_type="space", commit_message="Space card")
    api.upload_folder(folder_path=BACKEND, repo_id=repo_id, repo_type="space",
                      allow_patterns=["Dockerfile", "requirements.txt", "app/**", "eval/sample.pdf"],
                      ignore_patterns=["**/__pycache__/**", "**/*.pyc"],
                      commit_message="Deploy Folio API")

    host = repo_id.lower().replace("/", "-").replace("_", "-").replace(".", "-")
    print(f"Space:   https://huggingface.co/spaces/{repo_id}")
    print(f"API URL: https://{host}.hf.space   (RAG_API_URL on Vercel)")
    print("The first build takes about 10 minutes; then GET /health returns ok.")


if __name__ == "__main__":
    main()
