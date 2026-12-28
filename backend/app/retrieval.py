"""Hybrid search (BM25 + vectors), cross-encoder reranking and parent-page expansion,
always scoped to one user's documents plus the public samples."""
import logging
from functools import lru_cache

from app import config, db, ingest
from app.store import get_store

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL)


def rrf(*ranked_lists: list[dict], k: int = 60) -> list[dict]:
    """Reciprocal rank fusion: rank-based, so BM25 and cosine scores need no rescaling."""
    scores, items = {}, {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            scores[item["id"]] = scores.get(item["id"], 0.0) + 1.0 / (k + rank + 1)
            items[item["id"]] = item
    return [{**items[i], "score": s} for i, s in sorted(scores.items(), key=lambda x: -x[1])]


@lru_cache(maxsize=256)
def _doc_pages(doc_id: str) -> tuple[dict, dict]:
    pages = {p["page"]: p["text"] for p in ingest.load_pages(doc_id)}
    figures = {f["page"]: f["text"] for f in ingest.load_figures(doc_id)}
    return pages, figures


def forget_doc(doc_id: str) -> None:
    _doc_pages.cache_clear()


def confident_keyword_hits(ranked: list[dict], ratio: float | None = None) -> list[dict]:
    """BM25 hits worth fusing, or none.

    A question that shares a rare term with one page (a code, a name) gives BM25 a clear winner.
    A paraphrase shares only common words, so many pages score alike; fusing that list with plain
    RRF lifts pages found by both retrievers above the page vector search ranked first.
    """
    ratio = config.KEYWORD_CONFIDENCE if ratio is None else ratio
    if len(ranked) < 2 or ranked[0]["score"] >= ratio * ranked[1]["score"]:
        return ranked
    return []


def _live_doc_ids(user_id: str) -> set[str]:
    """Documents this user may search right now: their own and the public samples, ready only.

    Searching only these keeps out chunks of a document deleted while it was still being
    processed, and chunks another API instance still holds in its keyword index cache.
    """
    return {d["doc_id"] for d in db.list_documents(user_id) if d["state"] == "ready"}


def page_text(doc_id: str, page: int) -> str:
    pages, figures = _doc_pages(doc_id)
    text = pages.get(page, "")
    if page in figures:
        text += f"\n\n[Description of the figure on this page]\n{figures[page]}"
    return text[:8000]


def retrieve(query: str, user_id: str, doc_ids: list[str] | None = None, *, hybrid: bool | None = None,
             rerank: bool | None = None, parent_pages: bool | None = None) -> dict:
    hybrid = config.USE_HYBRID if hybrid is None else hybrid
    rerank = config.USE_RERANK if rerank is None else rerank
    parent_pages = config.USE_PARENT_PAGES if parent_pages is None else parent_pages

    live = _live_doc_ids(user_id)
    scope = sorted(live & set(doc_ids)) if doc_ids else sorted(live)
    if not scope:
        return {"passages": [], "hits": []}

    store = get_store()
    n = config.CANDIDATES if (hybrid or rerank) else config.TOP_K
    candidates = store.vector_search(query, n, user_id, scope)
    if hybrid:
        keyword = store.keyword_search(query, n, user_id, scope, tuple(sorted(live)))
        candidates = rrf(candidates, confident_keyword_hits(keyword))
    if rerank and candidates:
        try:
            scores = _reranker().predict([(query, c["text"]) for c in candidates])
        except Exception:
            # The reranker only reorders; keep the hybrid order rather than fail the answer.
            log.exception("rerank failed; using hybrid order")
        else:
            for c, s in zip(candidates, scores):
                c["score"] = float(s)
            candidates.sort(key=lambda c: -c["score"])
    top = candidates[: config.TOP_K]
    hits = [{"doc_id": c["doc_id"], "filename": c["filename"], "page": c["page"]} for c in top]

    if not parent_pages:
        return {"passages": top, "hits": hits}

    passages, seen = [], set()
    for c in top:
        key = (c["doc_id"], c["page"])
        if key in seen:
            continue
        seen.add(key)
        passages.append({**c, "text": page_text(*key) or c["text"]})
        if len(passages) >= config.MAX_PARENT_PAGES:
            break
    return {"passages": passages, "hits": hits}
