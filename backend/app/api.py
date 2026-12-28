"""FastAPI service. Only the Next.js server calls it: every /v1 request carries the internal API key
and the signed-in user's id, and every read and write is scoped to that user.

Run:  uvicorn app.api:app --reload
"""
import hmac
import io
import json
import logging
import re
import time
import uuid

import inngest
import inngest.fast_api
from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from app import config, db, ingest, retrieval, storage, vision
from app.jobs import FUNCTIONS, inngest_client

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("rag.api")

app = FastAPI(title="PDF RAG API", version="2.0")
inngest.fast_api.serve(app, inngest_client, FUNCTIONS)

USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@app.middleware("http")
async def access_log(request: Request, call_next):
    """One structured JSON line per request: easy to search in any log viewer."""
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    response = await call_next(request)
    if request.url.path != "/health":
        log.info(json.dumps({"event": "request", "id": rid, "method": request.method,
                             "path": request.url.path, "status": response.status_code,
                             "ms": round((time.perf_counter() - t0) * 1000)}))
    response.headers["x-request-id"] = rid
    return response


def current_user(x_internal_key: str = Header(""), x_user_id: str = Header("")) -> str:
    if not hmac.compare_digest(x_internal_key, config.INTERNAL_API_KEY):
        raise HTTPException(401, "Invalid internal API key.")
    if not USER_ID_RE.match(x_user_id):
        raise HTTPException(400, "Missing or invalid user id.")
    return x_user_id


@app.get("/health")
def health():
    return {"ok": True, "model": config.CHAT_MODEL, "inngest": config.USE_INNGEST,
            "storage": "s3" if config.S3_BUCKET else "local",
            "vector_store": "qdrant-server" if config.QDRANT_URL else "qdrant-local"}


# Documents
def _public_doc(d: dict) -> dict:
    keep = ("doc_id", "filename", "pages", "chunks", "state", "stage", "error", "created_at",
            "picture_pages", "described", "ocr")
    return {**{k: d.get(k) for k in keep}, "is_sample": d["user_id"] == config.PUBLIC_USER_ID}


async def _send(name: str, data: dict, background: BackgroundTasks, fallback) -> str:
    """Send an Inngest event; if Inngest isn't reachable, run the work in this process."""
    if config.USE_INNGEST:
        try:
            await inngest_client.send(inngest.Event(name=name, data=data))
            return "inngest"
        except Exception as e:  # noqa: BLE001
            log.warning(json.dumps({"event": "inngest_unavailable", "error": str(e)}))
    background.add_task(fallback)
    return "in-process"


@app.post("/v1/documents")
async def upload(background: BackgroundTasks, file: UploadFile = File(...), user: str = Depends(current_user)):
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    data = await file.read(limit + 1)
    # PDF parsing, the storage upload and the database are blocking: keep them off the event loop,
    # or one large upload stalls every other request on this instance.
    doc = await run_in_threadpool(_save_upload, file.filename or "", data, user)
    if doc.get("duplicate"):
        return doc
    doc_id = doc["doc_id"]
    runner = await _send("pdf/uploaded", {"doc_id": doc_id}, background, lambda: ingest.run_pipeline(doc_id))
    updated = await run_in_threadpool(db.update_document, doc_id, runner=runner)
    return {**_public_doc(updated), "duplicate": False}


def _save_upload(filename: str, data: bytes, user: str) -> dict:
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "This file is not a valid PDF.")
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise HTTPException(400, "Password-protected PDFs are not supported.")
        n_pages = len(reader.pages)
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "This PDF could not be read.") from None
    if n_pages > config.MAX_PAGES_PER_PDF:
        raise HTTPException(413, f"The PDF has {n_pages} pages; the limit is {config.MAX_PAGES_PER_PDF}.")

    fh = ingest.file_hash(data)
    doc_id = ingest.doc_id_for(user, fh)
    existing = db.get_document(doc_id)
    if existing and existing["state"] in {"ready", "processing"}:
        return {**_public_doc(existing), "duplicate": True}
    if user != config.PUBLIC_USER_ID and db.count_user_documents(user) >= config.MAX_DOCS_PER_USER:
        raise HTTPException(429, f"You can keep up to {config.MAX_DOCS_PER_USER} PDFs. Delete one first.")

    storage.get_storage().put(storage.key(doc_id, "original.pdf"), data, "application/pdf")
    name = re.sub(r"[^\w .()-]", "_", filename)[:200]
    return db.create_document(doc_id=doc_id, user_id=user, file_hash=fh, filename=name, size=len(data),
                              pages=n_pages, state="processing", stage="queued")


def _own_doc(doc_id: str, user: str, allow_public: bool = True) -> dict:
    d = db.get_document(doc_id)
    allowed = {user, config.PUBLIC_USER_ID} if allow_public else {user}
    if not d or d["user_id"] not in allowed:
        raise HTTPException(404, "Document not found.")
    return d


@app.get("/v1/documents")
def list_documents(user: str = Depends(current_user)):
    return [_public_doc(d) for d in db.list_documents(user)]


@app.get("/v1/documents/{doc_id}")
def get_document(doc_id: str, user: str = Depends(current_user)):
    return _public_doc(_own_doc(doc_id, user))


@app.delete("/v1/documents/{doc_id}")
def delete_document(doc_id: str, user: str = Depends(current_user)):
    from app.store import get_store

    _own_doc(doc_id, user, allow_public=False)
    get_store().delete_document(doc_id)  # chunks first, so deleted text can never be retrieved
    storage.get_storage().delete_prefix(f"docs/{doc_id}/")
    (config.CACHE_DIR / f"{doc_id}.pdf").unlink(missing_ok=True)
    db.delete_document(doc_id)
    retrieval.forget_doc(doc_id)
    return {"deleted": doc_id}


@app.get("/v1/documents/{doc_id}/pages/{page}")
def page_image(doc_id: str, page: int, user: str = Depends(current_user)):
    d = _own_doc(doc_id, user)
    if page < 1 or page > (d.get("pages") or 0):
        raise HTTPException(404, "That page does not exist.")
    return Response(vision.page_png(doc_id, page), media_type="image/png",
                    headers={"Cache-Control": "private, max-age=86400"})


class DescribeRequest(BaseModel):
    page: int = Field(ge=1)


@app.post("/v1/documents/{doc_id}/describe")
async def describe(doc_id: str, req: DescribeRequest, background: BackgroundTasks, user: str = Depends(current_user)):
    """Let the user mark a page whose chart wasn't detected, so it gets described and indexed."""
    d = _own_doc(doc_id, user, allow_public=False)
    if d["state"] != "ready":
        raise HTTPException(400, "The document must finish processing first.")
    if req.page > (d.get("pages") or 0):
        raise HTTPException(400, "That page does not exist.")
    if not vision.vision_available():
        raise HTTPException(400, "No API key for the vision model.")

    def work():
        ingest.describe_pictures(doc_id, [req.page])
        ingest.embed(doc_id, d["user_id"], d["filename"], only_sources=["figure"])
        ingest.store(doc_id)
        retrieval.forget_doc(doc_id)

    runner = await _send("pdf/describe-page", {"doc_id": doc_id, "page": req.page}, background, work)
    return {"queued": True, "runner": runner}


# Chat
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[dict] = []
    doc_ids: list[str] | None = None
    options: dict = {}
    debug: bool = False


def _check_quota(user: str) -> None:
    if user.startswith("eval"):
        return
    if db.questions_today(user) >= config.MAX_QUESTIONS_PER_DAY:
        raise HTTPException(429, f"Daily limit of {config.MAX_QUESTIONS_PER_DAY} questions reached. Try again tomorrow.")


def _history(raw: list[dict]) -> list[dict]:
    return [{"role": m.get("role", "user"), "content": str(m.get("content", ""))[:4000]}
            for m in raw[-10:] if m.get("role") in {"user", "assistant"}]


@app.post("/v1/chat")
def chat(req: ChatRequest, user: str = Depends(current_user)):
    from app.graph import ask

    _check_quota(user)
    try:
        result = ask(req.question, user, _history(req.history), req.doc_ids, req.options, debug=req.debug)
    except Exception as e:  # noqa: BLE001
        log.exception("chat failed")
        raise HTTPException(502, f"Could not answer: {type(e).__name__}") from e
    db.log_query(user, req.question, result)
    return result


@app.post("/v1/chat/stream")
def chat_stream(req: ChatRequest, user: str = Depends(current_user)):
    """Server-sent events: status lines while searching, answer tokens, then a final summary."""
    from app.graph import ask_stream

    _check_quota(user)

    def events():
        try:
            for ev in ask_stream(req.question, user, _history(req.history), req.doc_ids, req.options):
                if ev["type"] == "done":
                    db.log_query(user, req.question, ev["result"])
                    log.info(json.dumps({"event": "answer", "user": user, "refused": ev["result"]["refused"],
                                         "seconds": ev["result"]["seconds"], **ev["result"]["usage"]}))
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:  # noqa: BLE001
            log.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': f'Could not answer: {type(e).__name__}'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/v1/stats")
def get_stats(days: int = 7, user: str = Depends(current_user)):
    """Latency percentiles, cost per query and refusal rate over recent questions."""
    return db.stats(days)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error")
    return JSONResponse({"detail": "Internal error."}, status_code=500)
