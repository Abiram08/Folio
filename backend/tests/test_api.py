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


@pytest.fixture(autouse=True)
def fresh_rate_limits():
    from app import ratelimit
    ratelimit.reset()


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
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key-for-tests")  # the server pays: full answers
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
    monkeypatch.setattr(g, "get_llm", lambda api_key=None: fake)

    events = list(g.ask_stream("What was revenue?", "carol"))
    text = "".join(e["delta"] for e in events if e["type"] == "text")
    done = events[-1]["result"]
    assert text == "Revenue was $4.2 million [1], up 31%."
    assert done["citations"][0]["page"] == 1
    assert any(e["type"] == "status" for e in events) and any(e["type"] == "sources" for e in events)


VISITOR_KEY = "sk-ant-api03-" + "x" * 40


@pytest.fixture(scope="module")
def dave_doc(client, sample_pdf):
    up = client.post("/v1/documents", headers=hdr("dave"), files={"file": ("sample.pdf", sample_pdf, "application/pdf")})
    return wait_ready(client, "dave", up.json()["doc_id"])


def test_no_key_anywhere_gives_search_only_answers(client, dave_doc):
    assert client.get("/health").json()["server_key"] is False
    res = client.post("/v1/chat", headers=hdr("dave"), json={"question": "What was revenue in 2025?"}).json()
    assert res["key_source"] == "none" and res["mode"] == "search"
    assert res["answer"].startswith("**Search only.**")
    assert res["citations"][0]["page"] == 1 and "[1]" in res["answer"]
    assert res["usage"]["cost_usd"] == 0


def test_visitor_key_is_used_for_the_request_and_its_usage_shown(client, dave_doc, monkeypatch):
    import app.graph as g

    seen = []
    def fake(system, user, cfg):
        seen.append(((cfg or {}).get("configurable") or {}).get(g.KEY_FIELD))
        return "YES" if system.startswith("You judge") else "Revenue was $4.2 million [1]."
    monkeypatch.setattr(g, "_ask", fake)

    bad = client.post("/v1/chat", headers={**hdr("dave"), "x-llm-key": "not-a-key"}, json={"question": "q"})
    assert bad.status_code == 400

    before = client.get("/v1/usage", headers=hdr("dave")).json()["own_key"]["total"]["questions"]
    res = client.post("/v1/chat", headers={**hdr("dave"), "x-llm-key": VISITOR_KEY},
                      json={"question": "What was revenue in 2025?"}).json()
    assert res["key_source"] == "own" and res["citations"][0]["page"] == 1
    assert seen and all(k == VISITOR_KEY for k in seen)

    usage = client.get("/v1/usage", headers=hdr("dave")).json()
    assert usage["server_key"] is False
    assert usage["own_key"]["total"]["questions"] == before + 1
    assert usage["own_key"]["today"]["questions"] >= 1

    # the key itself is never written anywhere
    from app import db
    with db.engine().connect() as c:
        rows = [str(tuple(r)) for r in c.execute(db.query_log.select())]
    assert not any(VISITOR_KEY in r for r in rows)


def test_key_errors_become_readable_messages(client, dave_doc, monkeypatch):
    import app.graph as g

    class AnthropicAuthenticationError(Exception):  # the name langchain-anthropic raises
        pass
    def boom(system, user, cfg):
        raise AnthropicAuthenticationError("invalid x-api-key")
    monkeypatch.setattr(g, "_ask", boom)
    r = client.post("/v1/chat", headers={**hdr("dave"), "x-llm-key": VISITOR_KEY}, json={"question": "q"})
    assert r.status_code == 502 and "rejected this API key" in r.json()["detail"]


def test_rate_limits_per_user_and_per_ip(client, dave_doc, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "RATE_CHAT_PER_MIN_USER", 2)
    monkeypatch.setattr(config, "RATE_CHAT_PER_MIN_IP", 3)
    ask = lambda user, ip="203.0.113.9": client.post(  # noqa: E731
        "/v1/chat", headers={**hdr(user), "x-client-ip": ip}, json={"question": "revenue?"})

    assert [ask("dave").status_code for _ in range(3)] == [200, 200, 429]
    blocked = ask("dave")
    assert int(blocked.headers["retry-after"]) >= 1 and "Too many questions" in blocked.json()["detail"]
    # a new guest account on the same IP gets one more, then the IP limit stops it
    assert [ask("erin").status_code for _ in range(2)] == [200, 429]
    # another IP is unaffected
    assert ask("frank", ip="198.51.100.4").status_code == 200


def test_sliding_window_frees_up_after_the_window():
    from app.ratelimit import SlidingWindow
    w = SlidingWindow()
    assert [w.hit("k", 2, 60, now=t) for t in (0, 1)] == [0, 0]
    assert w.hit("k", 2, 60, now=2) == pytest.approx(58)
    assert w.hit("k", 2, 60, now=60.5) == 0
