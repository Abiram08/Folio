"""Inngest functions: durable, step-by-step ingestion. Each step is retried on its own and
finished steps are memoized, so a failure in "embed" never re-runs parsing or OCR.

Steps pass only small JSON results; page text, figures, chunks and vectors live in object storage.
"""
import logging
import os

import inngest

from app import db, ingest, retrieval, vision

inngest_client = inngest.Inngest(
    app_id="pdf_rag_chatbot",
    logger=logging.getLogger("rag.inngest"),
    # Dev server unless INNGEST_DEV=0; production needs INNGEST_EVENT_KEY and INNGEST_SIGNING_KEY.
    is_production=os.getenv("INNGEST_DEV", "1").strip().lower() in {"0", "false", "no"},
)


def _mark_failed(ctx: inngest.ContextSync) -> None:
    data = ctx.event.data or {}
    original = (data.get("event") or {}).get("data") or {}
    if doc_id := original.get("doc_id"):
        err = data.get("error") or {}
        db.update_document(doc_id, state="failed", stage="failed",
                           error=err.get("message", str(err)) if isinstance(err, dict) else str(err))


@inngest_client.create_function(
    fn_id="ingest-pdf",
    trigger=inngest.TriggerEvent(event="pdf/uploaded"),
    retries=3,
    on_failure=_mark_failed,
    concurrency=[inngest.Concurrency(limit=2)],  # bound memory use on a small instance
)
def ingest_pdf(ctx: inngest.ContextSync) -> dict:
    doc_id = ctx.event.data["doc_id"]
    doc = db.get_document(doc_id)
    if doc is None:  # deleted before processing started
        return {"skipped": True}
    step = ctx.step

    def stage(name, **kw):
        db.update_document(doc_id, stage=name, state="processing", **kw)

    stage("parsing")
    info = step.run("parse", ingest.parse, doc_id)
    stage("ocr", pages=info["pages"])
    ocr_info = step.run("ocr", ingest.ocr, doc_id) if info["needs_ocr"] else {"ocr_pages": []}

    stage("finding pictures", ocr=ocr_info)
    pics = step.run("find-pictures", ingest.find_pictures, doc_id)

    described = {"described": []}
    if pics["picture_pages"] and vision.vision_available():
        stage("describing pictures", picture_pages=pics["picture_pages"])
        described = step.run("describe-pictures", ingest.describe_pictures, doc_id, pics["picture_pages"])

    stage("embedding", picture_pages=pics["picture_pages"], described=described["described"])
    emb = step.run("embed", ingest.embed, doc_id, doc["user_id"], doc["filename"])
    stage("storing", chunks=emb["chunks"])
    stored = step.run("store", ingest.store, doc_id)

    db.update_document(doc_id, stage="done", state="ready", error=None)
    retrieval.forget_doc(doc_id)
    return {"doc_id": doc_id, **info, **emb, **stored}


@inngest_client.create_function(
    fn_id="describe-page",
    trigger=inngest.TriggerEvent(event="pdf/describe-page"),
    retries=2,
)
def describe_page(ctx: inngest.ContextSync) -> dict:
    doc_id, page = ctx.event.data["doc_id"], int(ctx.event.data["page"])
    doc = db.get_document(doc_id)
    if doc is None:
        return {"skipped": True}
    res = ctx.step.run("describe", ingest.describe_pictures, doc_id, [page])
    if res["described"]:
        ctx.step.run("embed", ingest.embed, doc_id, doc["user_id"], doc["filename"], ["figure"])
        ctx.step.run("store", ingest.store, doc_id)
        db.update_document(doc_id, described=sorted(set(doc.get("described", [])) | {page}))
        retrieval.forget_doc(doc_id)
    return res


FUNCTIONS = [ingest_pdf, describe_page]
