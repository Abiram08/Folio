from app.retrieval import rrf
from app.ingest import chunk_id, doc_id_for


def test_rrf_rewards_items_found_by_both():
    a = [{"id": "x"}, {"id": "y"}]
    b = [{"id": "y"}, {"id": "z"}]
    assert [i["id"] for i in rrf(a, b)][0] == "y"


def test_ids_are_deterministic_and_user_scoped():
    assert chunk_id("d1", 3, 0, "text") == chunk_id("d1", 3, 0, "text")
    assert doc_id_for("alice", "hash") != doc_id_for("bob", "hash")


def test_rerank_failure_keeps_hybrid_order(monkeypatch):
    from app import retrieval

    hits = [{"id": "a", "doc_id": "d", "filename": "f.pdf", "page": 1, "text": "x"},
            {"id": "b", "doc_id": "d", "filename": "f.pdf", "page": 2, "text": "y"}]

    class FakeStore:
        def vector_search(self, *a):
            return list(hits)

        def keyword_search(self, *a):
            return []

    class BrokenReranker:
        def predict(self, pairs):
            raise RuntimeError("not enough memory")

    monkeypatch.setattr(retrieval, "_live_doc_ids", lambda user_id: {"d"})
    monkeypatch.setattr(retrieval, "get_store", lambda: FakeStore())
    monkeypatch.setattr(retrieval, "_reranker", lambda: BrokenReranker())
    res = retrieval.retrieve("q", "alice", hybrid=False, rerank=True, parent_pages=False)
    assert [h["page"] for h in res["hits"]] == [1, 2]


def test_search_only_covers_ready_documents(monkeypatch):
    """A deleted or unfinished document is never searched, even if its chunks are still stored."""
    from app import retrieval

    seen = []

    class FakeStore:
        def vector_search(self, query, k, user_id, doc_ids):
            seen.append(doc_ids)
            return []

        def keyword_search(self, *a):
            return []

    monkeypatch.setattr(retrieval, "get_store", lambda: FakeStore())
    monkeypatch.setattr(retrieval, "_live_doc_ids", lambda user_id: {"live"})
    retrieval.retrieve("q", "alice", ["live", "deleted"], rerank=False, parent_pages=False)
    assert seen == [["live"]]

    monkeypatch.setattr(retrieval, "_live_doc_ids", lambda user_id: set())
    assert retrieval.retrieve("q", "alice", rerank=False)["passages"] == []
    assert len(seen) == 1


def test_keyword_tokens_drop_filler_words():
    from app.store import _tokens

    assert _tokens("What time does the Berlin canteen open?") == ["time", "berlin", "canteen", "open"]


def test_keyword_hits_fused_only_when_confident():
    from app.retrieval import confident_keyword_hits

    clear = [{"id": "a", "score": 9.0}, {"id": "b", "score": 2.0}]
    flat = [{"id": "a", "score": 2.1}, {"id": "b", "score": 2.0}]
    assert confident_keyword_hits(clear, 1.25) == clear
    assert confident_keyword_hits(flat, 1.25) == []
    assert confident_keyword_hits(flat[:1], 1.25) == flat[:1]
