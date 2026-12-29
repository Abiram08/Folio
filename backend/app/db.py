"""Document status and query logs. SQLite locally, Postgres in production (same code, SQLAlchemy Core)."""
import json
import statistics
import time
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import (
    JSON, Boolean, Column, Float, Integer, MetaData, String, Table, Text, create_engine, func, inspect,
    select, text,
)

from app import config

metadata = MetaData()

documents = Table(
    "rag_documents", metadata,
    Column("doc_id", String(32), primary_key=True),
    Column("user_id", String(64), index=True, nullable=False),
    Column("file_hash", String(32), nullable=False),
    Column("filename", String(255), nullable=False),
    Column("size", Integer, default=0),
    Column("pages", Integer, default=0),
    Column("chunks", Integer, default=0),
    Column("state", String(16), default="processing"),  # processing | ready | failed
    Column("stage", String(64), default="queued"),
    Column("error", Text, nullable=True),
    Column("info", JSON, default=dict),  # ocr pages, picture pages, runner...
    Column("created_at", Float, default=time.time),
    Column("updated_at", Float, default=time.time),
)

query_log = Table(
    "rag_query_log", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", String(64), index=True),
    Column("day", String(10), index=True),  # UTC date, for the daily cap
    Column("created_at", Float, default=time.time),
    Column("question", Text),
    Column("answer", Text),
    Column("refused", Boolean),
    Column("rewrites", Integer),
    Column("latency_ms", Integer),
    Column("input_tokens", Integer),
    Column("output_tokens", Integer),
    Column("cost_usd", Float),
    Column("trace", JSON),
    Column("key_source", String(8)),  # own (visitor's key) | server | none (search only)
)

_DOC_FIELDS = {c.name for c in documents.columns}


@lru_cache(maxsize=1)
def engine():
    url = config.DATABASE_URL
    if url.startswith("postgres://"):  # Neon/Heroku style
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    kwargs = {"pool_pre_ping": True} if url.startswith("postgresql") else {}
    eng = create_engine(url, **kwargs)
    metadata.create_all(eng)
    _add_missing_columns(eng)
    return eng


def _add_missing_columns(eng) -> None:
    """create_all makes new tables but never alters old ones: add columns added since."""
    have = {c["name"] for c in inspect(eng).get_columns("rag_query_log")}
    if "key_source" not in have:
        with eng.begin() as c:
            c.execute(text("ALTER TABLE rag_query_log ADD COLUMN key_source VARCHAR(8)"))


def _row(r) -> dict | None:
    if r is None:
        return None
    d = dict(r._mapping)
    info = d.pop("info", None) or {}
    if isinstance(info, str):
        info = json.loads(info)
    return {**info, **d}


# Documents
def create_document(**fields) -> dict:
    now = time.time()
    fields.setdefault("info", {})
    with engine().begin() as c:
        c.execute(documents.delete().where(documents.c.doc_id == fields["doc_id"]))
        c.execute(documents.insert().values(created_at=now, updated_at=now, **fields))
    return get_document(fields["doc_id"])


def update_document(doc_id: str, **fields) -> dict | None:
    cols = {k: v for k, v in fields.items() if k in _DOC_FIELDS}
    extra = {k: v for k, v in fields.items() if k not in _DOC_FIELDS}
    with engine().begin() as c:
        if extra:
            cur = c.execute(select(documents.c.info).where(documents.c.doc_id == doc_id)).scalar()
            info = (json.loads(cur) if isinstance(cur, str) else cur) or {}
            cols["info"] = {**info, **extra}
        cols["updated_at"] = time.time()
        c.execute(documents.update().where(documents.c.doc_id == doc_id).values(**cols))
    return get_document(doc_id)


def get_document(doc_id: str) -> dict | None:
    with engine().connect() as c:
        return _row(c.execute(select(documents).where(documents.c.doc_id == doc_id)).first())


def list_documents(user_id: str) -> list[dict]:
    q = (select(documents)
         .where(documents.c.user_id.in_([user_id, config.PUBLIC_USER_ID]))
         .order_by(documents.c.created_at.desc()))
    with engine().connect() as c:
        return [_row(r) for r in c.execute(q)]


def count_user_documents(user_id: str) -> int:
    with engine().connect() as c:
        return c.execute(select(func.count()).select_from(documents)
                         .where(documents.c.user_id == user_id)).scalar() or 0


def delete_document(doc_id: str) -> None:
    with engine().begin() as c:
        c.execute(documents.delete().where(documents.c.doc_id == doc_id))


# Queries
def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def questions_today(user_id: str) -> int:
    with engine().connect() as c:
        return c.execute(select(func.count()).select_from(query_log)
                         .where(query_log.c.user_id == user_id, query_log.c.day == today())).scalar() or 0


def log_query(user_id: str, question: str, result: dict, key_source: str = "server") -> None:
    usage = result.get("usage", {})
    with engine().begin() as c:
        c.execute(query_log.insert().values(
            user_id=user_id, day=today(), created_at=time.time(), question=question[:2000],
            answer=result.get("answer", "")[:8000], refused=bool(result.get("refused")),
            rewrites=result.get("rewrites", 0), latency_ms=int(result.get("seconds", 0) * 1000),
            input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
            cost_usd=usage.get("cost_usd", 0.0), trace=result.get("trace", []), key_source=key_source,
        ))


def usage(user_id: str, key_source: str = "own") -> dict:
    """Questions, tokens and cost on this account's own key: today (UTC) and all time."""
    cols = (func.count(), func.coalesce(func.sum(query_log.c.input_tokens), 0),
            func.coalesce(func.sum(query_log.c.output_tokens), 0),
            func.coalesce(func.sum(query_log.c.cost_usd), 0.0))
    base = select(*cols).where(query_log.c.user_id == user_id, query_log.c.key_source == key_source)

    def pack(row) -> dict:
        return {"questions": int(row[0]), "input_tokens": int(row[1]), "output_tokens": int(row[2]),
                "cost_usd": round(float(row[3]), 6)}

    with engine().connect() as c:
        return {"today": pack(c.execute(base.where(query_log.c.day == today())).first()),
                "total": pack(c.execute(base).first())}


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(p) - 1]


def stats(days: int = 7) -> dict:
    since = time.time() - days * 86400
    with engine().connect() as c:
        rows = list(c.execute(select(query_log.c.latency_ms, query_log.c.cost_usd, query_log.c.refused,
                                     query_log.c.rewrites).where(query_log.c.created_at >= since)))
    lat = sorted(r.latency_ms / 1000 for r in rows)
    costs = [r.cost_usd or 0 for r in rows]
    n = len(rows)
    return {
        "window_days": days,
        "questions": n,
        "latency_p50_s": round(_pct(lat, 50), 2),
        "latency_p95_s": round(_pct(lat, 95), 2),
        "avg_cost_usd": round(sum(costs) / n, 5) if n else 0,
        "total_cost_usd": round(sum(costs), 4),
        "refusal_rate": round(sum(1 for r in rows if r.refused) / n, 3) if n else 0,
        "rewrite_rate": round(sum(1 for r in rows if r.rewrites) / n, 3) if n else 0,
    }
