"""Object storage for PDFs, page images and the files passed between pipeline steps.

Local disk in development; any S3-compatible bucket (Cloudflare R2, AWS S3, MinIO) in production,
so the API container is stateless and a restart loses nothing.
"""
import json
from functools import lru_cache
from pathlib import Path

from app import config


class LocalStorage:
    def __init__(self, root: Path):
        self.root = root / "objects"
        self.root.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        return self.root / key

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get(self, key: str) -> bytes | None:
        p = self._p(key)
        return p.read_bytes() if p.exists() else None

    def exists(self, key: str) -> bool:
        return self._p(key).exists()

    def delete_prefix(self, prefix: str) -> None:
        import shutil

        target = self._p(prefix)
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink()


class S3Storage:
    def __init__(self):
        import boto3

        self.bucket = config.S3_BUCKET
        self.client = boto3.client(
            "s3",
            endpoint_url=config.S3_ENDPOINT_URL or None,
            aws_access_key_id=config.S3_ACCESS_KEY_ID or None,
            aws_secret_access_key=config.S3_SECRET_ACCESS_KEY or None,
            region_name=config.S3_REGION,
        )

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def get(self, key: str) -> bytes | None:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self.client.exceptions.NoSuchKey:
            return None

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:  # noqa: BLE001 - botocore raises ClientError 404
            return False

    def delete_prefix(self, prefix: str) -> None:
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})


@lru_cache(maxsize=1)
def get_storage():
    return S3Storage() if config.S3_BUCKET else LocalStorage(config.DATA_DIR)


# Keys: everything for one document lives under docs/<doc_id>/
def key(doc_id: str, name: str) -> str:
    return f"docs/{doc_id}/{name}"


def put_json(doc_id: str, name: str, data) -> None:
    get_storage().put(key(doc_id, name), json.dumps(data, ensure_ascii=False).encode(), "application/json")


def get_json(doc_id: str, name: str, default=None):
    raw = get_storage().get(key(doc_id, name))
    return json.loads(raw) if raw is not None else default


def local_pdf(doc_id: str) -> Path:
    """A local copy of the PDF for libraries that need a file path. Cached on this machine."""
    p = config.CACHE_DIR / f"{doc_id}.pdf"
    if not p.exists():
        data = get_storage().get(key(doc_id, "original.pdf"))
        if data is None:
            raise FileNotFoundError(f"PDF for {doc_id} is missing from storage")
        p.write_bytes(data)
    return p
