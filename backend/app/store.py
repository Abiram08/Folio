"""Embeddings, the Qdrant collection and per-user BM25 keyword indexes.

Every point carries user_id and doc_id, and every search is filtered to the caller's documents
plus the public samples, so one user can never retrieve another user's pages.
"""
import re
import threading
import time
from functools import lru_cache

import numpy as np
from qdrant_client import QdrantClient, models

from app import config

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL)


def embed_documents(texts: list[str]) -> np.ndarray:
    return _embedder().encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)


def embed_query(text: str) -> np.ndarray:
    return _embedder().encode(BGE_QUERY_PREFIX + text, normalize_embeddings=True)


# Words that appear on nearly every page, so they only add noise to BM25 scores.
STOPWORDS = frozenset("""
a about after all also am an and any are as at be been before being but by can could did do does
for from get had has have how i if in into is it its may me might must my no not of on or our
per should so than that the their them then there these they this to up us was we were what
when where which while who why will with would you your
""".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


def scope_filter(user_id: str, doc_ids: list[str] | None = None) -> models.Filter:
    must = [models.FieldCondition(key="user_id",
                                  match=models.MatchAny(any=[user_id, config.PUBLIC_USER_ID]))]
    if doc_ids:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)))
    return models.Filter(must=must)


class Store:
    def __init__(self):
        if config.QDRANT_URL:
            self.client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY or None, timeout=30)
        else:
            config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(config.QDRANT_PATH))
        if not self.client.collection_exists(config.COLLECTION):
            self.client.create_collection(
                config.COLLECTION,
                vectors_config=models.VectorParams(size=config.EMBED_DIM, distance=models.Distance.COSINE),
            )
        if config.QDRANT_URL:  # payload indexes keep filtered search fast on a server
            for field in ("user_id", "doc_id"):
                self.client.create_payload_index(config.COLLECTION, field, models.PayloadSchemaType.KEYWORD)
        self._lock = threading.Lock()
        self._bm25: dict[str, tuple[tuple, float, object, list[dict]]] = {}  # user -> (key, built_at, index, payloads)

    # writes
    def upsert(self, chunks: list[dict], vectors: np.ndarray) -> int:
        if not chunks:
            return 0
        ids = [c["id"] for c in chunks]
        existing = {str(p.id) for p in self.client.retrieve(config.COLLECTION, ids=ids)}
        points = [
            models.PointStruct(id=c["id"], vector=v.tolist(), payload={k: c[k] for k in c if k != "id"})
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(config.COLLECTION, points=points[i:i + 256])
        return len(set(ids) - existing)

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(config.COLLECTION, points_selector=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]))

    def count(self, flt: models.Filter | None = None) -> int:
        return self.client.count(config.COLLECTION, count_filter=flt, exact=True).count

    # reads
    def vector_search(self, query: str, k: int, user_id: str, doc_ids: list[str] | None = None) -> list[dict]:
        res = self.client.query_points(
            config.COLLECTION, query=embed_query(query).tolist(), limit=k,
            query_filter=scope_filter(user_id, doc_ids), with_payload=True,
        )
        return [{**p.payload, "id": str(p.id), "score": p.score} for p in res.points]

    def _bm25_index(self, user_id: str, version: tuple = ()):
        """BM25 over the user's chunks. Rebuilt when their chunk count or set of documents
        changes, so any API instance notices uploads and deletes without shared invalidation
        (a count alone misses a delete followed by an upload of the same size)."""
        flt = scope_filter(user_id)
        n = (self.count(flt), version)
        with self._lock:
            cached = self._bm25.get(user_id)
            if cached and cached[0] == n:
                return cached[2], cached[3]
        payloads, offset = [], None
        while True:
            batch, offset = self.client.scroll(config.COLLECTION, scroll_filter=flt, limit=1000,
                                               offset=offset, with_payload=True, with_vectors=False)
            payloads += [{**p.payload, "id": str(p.id)} for p in batch]
            if offset is None:
                break
        from rank_bm25 import BM25Okapi

        index = BM25Okapi([_tokens(p["text"]) for p in payloads]) if payloads else None
        with self._lock:
            if len(self._bm25) > 500:  # bound memory on a busy demo
                self._bm25.pop(min(self._bm25, key=lambda u: self._bm25[u][1]))
            self._bm25[user_id] = (n, time.time(), index, payloads)
        return index, payloads

    def keyword_search(self, query: str, k: int, user_id: str, doc_ids: list[str] | None = None,
                       version: tuple = ()) -> list[dict]:
        index, payloads = self._bm25_index(user_id, version)
        if index is None:
            return []
        scores = index.get_scores(_tokens(query))
        allowed = set(doc_ids or [])
        out = []
        for i in np.argsort(scores)[::-1]:
            if scores[i] <= 0 or len(out) >= k:
                break
            if allowed and payloads[i]["doc_id"] not in allowed:
                continue
            out.append({**payloads[i], "score": float(scores[i])})
        return out


_store = None
_store_lock = threading.Lock()


def get_store() -> Store:
    global _store
    with _store_lock:
        if _store is None:
            import atexit

            _store = Store()
            atexit.register(_store.client.close)
        return _store
