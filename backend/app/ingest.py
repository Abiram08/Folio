"""Load, OCR, chunk, embed and store. Each step reads and writes files in object storage under
docs/<doc_id>/, so pipeline steps pass only small JSON results and any instance can run any step."""
import hashlib
import io
import threading
import uuid

import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config, db, storage, vision


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def doc_id_for(user_id: str, fh: str) -> str:
    # Scoped per user: the same PDF uploaded by two users becomes two separate documents.
    return hashlib.sha256(f"{user_id}:{fh}".encode()).hexdigest()[:16]


def load_pages(doc_id: str) -> list[dict]:
    return storage.get_json(doc_id, "pages.json", [])


def load_figures(doc_id: str) -> list[dict]:
    return storage.get_json(doc_id, "figures.json", [])


# Step 1: parse
def parse(doc_id: str) -> dict:
    reader = PdfReader(str(storage.local_pdf(doc_id)))
    pages = []
    for i, pdf_page in enumerate(reader.pages):
        text = (pdf_page.extract_text() or "").strip()
        pages.append({
            "page": i + 1,
            "text": text,
            "source": "text",
            "needs_ocr": len(text) < config.OCR_MIN_CHARS,
        })
    storage.put_json(doc_id, "pages.json", pages)
    return {"pages": len(pages), "needs_ocr": [p["page"] for p in pages if p["needs_ocr"]]}


# Step 2: OCR pages with little or no text
def ocr(doc_id: str) -> dict:
    pages = load_pages(doc_id)
    todo = [p for p in pages if p["needs_ocr"]][: config.MAX_OCR_PAGES]
    done, failed = [], []
    for p in todo:
        try:
            text = vision.ocr_page(storage.local_pdf(doc_id), p["page"])
        except vision.OCRUnavailable as e:
            return {"ocr_pages": [], "skipped": str(e)}
        if len(text.strip()) >= 10:
            p.update(text=text.strip(), source="ocr")
            done.append(p["page"])
        else:
            failed.append(p["page"])
    storage.put_json(doc_id, "pages.json", pages)
    return {"ocr_pages": done, "unreadable": failed}


# Steps 3 and 4: find and describe pictures
def find_pictures(doc_id: str) -> dict:
    low_text = {p["page"] for p in load_pages(doc_id) if p["needs_ocr"]}
    found = vision.find_picture_pages(storage.local_pdf(doc_id), low_text=low_text)
    return {"picture_pages": found[: config.MAX_VISION_PAGES]}


def describe_pictures(doc_id: str, page_numbers: list[int]) -> dict:
    figures = {f["page"]: f for f in load_figures(doc_id)}
    new = []
    for page in page_numbers:
        if page in figures:
            continue
        desc = vision.describe_image(vision.page_png(doc_id, page))
        if desc:
            figures[page] = {"page": page, "text": desc}
            new.append(page)
    storage.put_json(doc_id, "figures.json", sorted(figures.values(), key=lambda f: f["page"]))
    return {"described": new}


# Step 5: chunk and embed
_splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)


def chunk_id(doc_id: str, page: int, n: int, kind: str) -> str:
    # Deterministic: re-processing a document overwrites its points instead of duplicating them.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{page}:{kind}:{n}"))


def build_chunks(doc_id: str, user_id: str, filename: str) -> list[dict]:
    base = {"doc_id": doc_id, "user_id": user_id, "filename": filename}
    chunks = []
    for p in load_pages(doc_id):
        for n, piece in enumerate(_splitter.split_text(p["text"])):
            chunks.append({"id": chunk_id(doc_id, p["page"], n, p["source"]), "text": piece,
                           "page": p["page"], "chunk": n, "source": p["source"], **base})
    for f in load_figures(doc_id):
        for n, piece in enumerate(_splitter.split_text(f["text"])):
            chunks.append({"id": chunk_id(doc_id, f["page"], n, "figure"),
                           "text": f"[Figure on page {f['page']}] {piece}",
                           "page": f["page"], "chunk": n, "source": "figure", **base})
    return chunks


def embed(doc_id: str, user_id: str, filename: str, only_sources: list[str] | None = None) -> dict:
    from app.store import embed_documents

    if config.FAIL_EMBED_ONCE:
        marker = storage.key(doc_id, "embed_failed_once")
        if not storage.get_storage().exists(marker):
            storage.get_storage().put(marker, b"1")
            raise RuntimeError("FAIL_EMBED_ONCE: forced embedding failure (the retry will succeed)")

    chunks = build_chunks(doc_id, user_id, filename)
    if only_sources:
        chunks = [c for c in chunks if c["source"] in set(only_sources)]
    vectors = embed_documents([c["text"] for c in chunks]) if chunks else np.zeros((0, config.EMBED_DIM))
    buf = io.BytesIO()
    np.save(buf, np.asarray(vectors, dtype=np.float32))
    storage.put_json(doc_id, "chunks.json", chunks)
    storage.get_storage().put(storage.key(doc_id, "vectors.npy"), buf.getvalue())
    return {"chunks": len(chunks)}


def store(doc_id: str) -> dict:
    from app.store import get_store

    chunks = storage.get_json(doc_id, "chunks.json", [])
    raw = storage.get_storage().get(storage.key(doc_id, "vectors.npy"))
    vectors = np.load(io.BytesIO(raw)) if raw else np.zeros((0, config.EMBED_DIM))
    added = get_store().upsert(chunks, vectors)
    if db.get_document(doc_id) is None:
        # Deleted while this step ran: remove what was just written so nothing is left behind.
        get_store().delete_document(doc_id)
        return {"stored": 0, "new": 0, "deleted": True}
    return {"stored": len(chunks), "new": added}


# In-process runs share one machine: page rendering, OCR and embedding all peak in memory, so on a
# small host two PDFs indexed at once can run it out of memory. Extra uploads wait their turn.
_pipeline_slots = threading.BoundedSemaphore(max(1, config.INGEST_CONCURRENCY))


def run_pipeline(doc_id: str) -> None:
    """The whole pipeline in one process, used when Inngest is not reachable."""
    with _pipeline_slots:
        _run_pipeline(doc_id)


def _run_pipeline(doc_id: str) -> None:
    doc = db.get_document(doc_id)
    if doc is None:  # deleted while it waited for a slot
        return
    try:
        db.update_document(doc_id, stage="parsing")
        info = parse(doc_id)
        db.update_document(doc_id, pages=info["pages"], stage="ocr")
        ocr_info = ocr(doc_id) if info["needs_ocr"] else {"ocr_pages": []}
        db.update_document(doc_id, ocr=ocr_info, stage="finding pictures")
        pics = find_pictures(doc_id)
        db.update_document(doc_id, picture_pages=pics["picture_pages"], stage="describing pictures")
        desc = (describe_pictures(doc_id, pics["picture_pages"])
                if pics["picture_pages"] and vision.vision_available() else {"described": []})
        db.update_document(doc_id, described=desc["described"], stage="embedding")
        e = embed(doc_id, doc["user_id"], doc["filename"])
        db.update_document(doc_id, chunks=e["chunks"], stage="storing")
        store(doc_id)
        db.update_document(doc_id, stage="done", state="ready", error=None)
    except Exception as e:  # noqa: BLE001 - surface any failure in the UI
        db.update_document(doc_id, stage="failed", state="failed", error=f"{type(e).__name__}: {e}")
        raise
