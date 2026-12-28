"""End-to-end API tests on a generated PDF, with the language model stubbed out."""
import time

import pytest
from fastapi.testclient import TestClient

H = {"x-internal-key": "test-key"}


def hdr(user):
    return {**H, "x-user-id": user}


@pytest.fixture(scope="module")
def client():
    from app.api import app
    return TestClient(app)


@pytest.fixture(scope="module")
def sample_pdf():
    import subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts" / "make_sample_pdf.py")], check=True)
    return (root / "eval" / "sample.pdf").read_bytes()


def wait_ready(client, user, doc_id):
    for _ in range(120):
        d = client.get(f"/v1/documents/{doc_id}", headers=hdr(user)).json()
        if d["state"] != "processing":
            return d
        time.sleep(0.5)
    raise AssertionError("document never finished")


def test_requires_internal_key(client):
    assert client.get("/v1/documents", headers={"x-user-id": "alice"}).status_code == 401
    assert client.get("/v1/documents", headers={**H, "x-user-id": "bad id!"}).status_code == 400


def test_rejects_non_pdf(client):
    r = client.post("/v1/documents", headers=hdr("alice"), files={"file": ("a.pdf", b"hello", "application/pdf")})
    assert r.status_code == 400


def test_upload_isolation_and_delete(client, sample_pdf, monkeypatch):
    up = client.post("/v1/documents", headers=hdr("alice"), files={"file": ("sample.pdf", sample_pdf, "application/pdf")})
    assert up.status_code == 200, up.text
    doc_id = up.json()["doc_id"]
    doc = wait_ready(client, "alice", doc_id)
    assert doc["state"] == "ready", doc
    assert doc["chunks"] > 0

    # same file again adds nothing
    again = client.post("/v1/documents", headers=hdr("alice"), files={"file": ("sample.pdf", sample_pdf, "application/pdf")})
    assert again.json()["duplicate"] is True

    # bob can't see, fetch or delete alice's document, and his search never returns her pages
    assert client.get("/v1/documents", headers=hdr("bob")).json() == []
    assert client.get(f"/v1/documents/{doc_id}/pages/1", headers=hdr("bob")).status_code == 404
    assert client.delete(f"/v1/documents/{doc_id}", headers=hdr("bob")).status_code == 404
    from app.retrieval import retrieve
    assert retrieve("revenue in 2025", "bob")["passages"] == []
    alice_hits = retrieve("revenue in 2025", "alice")["passages"]
    assert alice_hits and alice_hits[0]["page"] == 1

    # page image works for the owner
    img = client.get(f"/v1/documents/{doc_id}/pages/1", headers=hdr("alice"))
    assert img.status_code == 200 and img.content[:4] == b"\x89PNG"

    # chat with a stubbed model: cites page 1, and streaming gives the same answer
    import app.graph as g
    def fake(system, user, cfg):
        if system.startswith("You judge"):
            return "YES" if "4.2 million" in user else "NO"
        if system.startswith("The search below"):
            return "something else"
        return "Revenue was $4.2 million [1]. Also [8]."
    monkeypatch.setattr(g, "_ask", fake)
    res = client.post("/v1/chat", headers=hdr("alice"), json={"question": "What was revenue in 2025?"}).json()
    assert res["answer"] == "Revenue was $4.2 million [1]. Also." and res["citations"][0]["page"] == 1
    refused = client.post("/v1/chat", headers=hdr("bob"), json={"question": "What was revenue in 2025?"}).json()
    assert refused["refused"] is True

    stats = client.get("/v1/stats", headers=hdr("alice")).json()
    assert stats["questions"] == 2

    # delete removes chunks, files and the record
    assert client.delete(f"/v1/documents/{doc_id}", headers=hdr("alice")).status_code == 200
    assert retrieve("revenue in 2025", "alice")["passages"] == []
    assert client.get("/v1/documents", headers=hdr("alice")).json() == []


def test_streaming_answer_with_fake_model(client, sample_pdf, monkeypatch):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    import app.graph as g

    up = client.post("/v1/documents", headers=hdr("carol"), files={"file": ("sample.pdf", sample_pdf, "application/pdf")})
    wait_ready(client, "carol", up.json()["doc_id"])
    replies = iter([AIMessage(content="YES"), AIMessage(content="Revenue was $4.2 million [1], up 31% [5].")])
    fake = GenericFakeChatModel(messages=replies)
    monkeypatch.setattr(g, "get_llm", lambda: fake)

    events = list(g.ask_stream("What was revenue?", "carol"))
    text = "".join(e["delta"] for e in events if e["type"] == "text")
    done = events[-1]["result"]
    assert text == "Revenue was $4.2 million [1], up 31%."
    assert done["citations"][0]["page"] == 1
    assert any(e["type"] == "status" for e in events) and any(e["type"] == "sources" for e in events)
