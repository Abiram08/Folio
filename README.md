# Folio

Ask questions about your PDFs and get answers that cite the page they came from.

Upload PDFs and ask questions about them. Answers stream in with clickable page citations, and when
the documents don't contain the answer the bot says "I don't know" instead of guessing. Scanned
pages are read with OCR and charts are described by a vision model, so both are searchable.

**Stack:** Next.js (Vercel AI SDK + AI Elements),
FastAPI, LangGraph, ONNX Runtime, Inngest, Qdrant, Postgres, Cloudflare R2, Claude Haiku 5.5

## How it works

```
Ingestion: Inngest durable workflow, one retried step each
  upload ─► parse ─► OCR (scans) ─► find charts ─► describe charts (vision) ─► embed ─► store in Qdrant

Each question: LangGraph corrective-RAG graph
  question ─► rewrite follow-up as standalone ─► hybrid retrieve ─► grade passages
                                                     ▲                 │ relevant ─► answer, cite pages (streamed)
                                                     └── rewrite once ◄┤ weak
                                                                       └ still weak ─► "I don't know"
```

```
Browser ─► Next.js on Vercel (auth, chat history, streaming UI)
              │ server-to-server: internal key + user id
              ▼
           FastAPI on Cloud Run ─► Qdrant Cloud · Neon Postgres · Cloudflare R2
              ▲
           Inngest Cloud (runs ingestion steps)
```

## What's in it

**Retrieval**
- **Hybrid search:** BM25 keyword search and dense vectors (bge-small-en-v1.5), merged with reciprocal rank fusion.
- **Cross-encoder reranking** (ms-marco-MiniLM-L-6-v2) over 20 candidates per retriever.
- **Parent-page retrieval:** search small chunks (800 characters, 120 overlap), then give the model the full page of the best matches.
- **Corrective RAG:** an LLM grades the passages, rewrites the search once if they're weak, and otherwise refuses.
- **Conversational query reformulation**, so "what about its limits?" works.

**Multimodal ingestion**
- OCR for scanned pages (Tesseract).
- Chart detection (embedded images and vector drawings) and vision-model descriptions, indexed with their page numbers.
- Users can mark a page whose chart wasn't detected.

**Grounding and guardrails**
- Citations are passage ids that the code checks against what was actually retrieved; invalid ids are removed.
- An answer with no valid citation becomes "I don't know". The streaming path enforces this too, by holding text back until the first valid citation arrives.
- PDF text is wrapped as untrusted data, so instructions inside a PDF are ignored (the sample PDF includes one to test this).

**Production setup**
- **Multi-tenant isolation:** every vector, file and record carries a user id, and every query filters on it. A test proves user B can't retrieve user A's pages.
- **Stateless API:** metadata in Postgres, files in S3-compatible storage (R2), vectors in Qdrant server, so a restart loses nothing.
- **Durable ingestion** with per-step retries (Inngest). Steps pass small JSON; page text, chunks and vectors go through object storage.
- **Idempotent indexing:** chunk ids are derived from the document, page and chunk number, so re-uploading changes nothing.
- **Bring your own key:** the public demo runs with no server API key. Without a key you get search-only answers (the best matching passages, with page citations); paste your own Anthropic key and it answers with Claude, and shows the questions, tokens and cost spent on your key today and in total. The key stays in the browser and is used for one request at a time: never stored or logged (a test checks it never reaches the database).
- **Rate limits:** sliding windows per user and per client IP (8 questions a minute per user, 20 per IP, 10 uploads an hour), with `429` and `Retry-After`. The IP limit stops one visitor from creating many guest accounts to get around the per-user limit. Plus daily caps (30–50 questions on the server's key, 300 on your own), PDF size, page and count limits.
- **Observability:** structured JSON logs, per-query token usage and cost, and a `/v1/stats` endpoint with p50/p95 latency, cost per query and refusal rate.
- **CI:** backend tests (offline, with a stubbed model), frontend lint, types and build, a Docker build, and a manually started evaluation workflow.

## Evaluation

### Retrieval benchmark (measured)

`backend/eval/retrieval_benchmark.py` builds a 40-page handbook designed to be confusing: 5 offices
x 8 topics, every page shaped alike. It asks 90 questions: 40 that reuse the page's words, 40
paraphrases ("the German office" for Berlin, "grab lunch" for canteen) and 10 that name a code only
one page contains ("which office uses extension 4821?"). Each question is scored on whether the
right page was retrieved, with each pipeline stage switched on or off.

| Configuration | Hit@1 | Hit@5 | MRR | p50 latency |
|---|---|---|---|---|
| Vector only (bge-small) | 86.7% | 98.9% | 0.919 | 104 ms |
| Hybrid, plain RRF (first version) | 66.7% | 78.9% | 0.721 | 82 ms |
| Hybrid, confidence-gated RRF, no rerank | 88.9% | 100% | 0.937 | 94 ms |
| Vector + cross-encoder rerank | 92.2% | 100% | 0.959 | 805 ms |
| **Hybrid (gated) + rerank: the shipped pipeline** | **92.2%** | **100%** | **0.959** | 718 ms |

By question type (Hit@1):

| Configuration | Literal | Paraphrased | Exact code |
|---|---|---|---|
| Vector only | 100% | 80.0% | 60% |
| Hybrid, plain RRF (first version) | 100% | **30.0%** | 80% |
| Hybrid, confidence-gated RRF | 100% | 80.0% | 80% |
| Hybrid (gated) + rerank | 100% | 82.5% | **100%** |

What it showed, and what changed because of it:
- **The cross-encoder reranker is the stage that matters most.** It lifts Hit@1 from 86.7% to
  92.2%, and questions about an exact code from 60% to 100%; embeddings are poor at matching numbers.
- **Plain reciprocal rank fusion hurt paraphrased questions (80% to 30% Hit@1).** A paraphrase shares
  no words with its page, so BM25 returns pages that match only common words, and RRF ranks any
  page found by both retrievers above the page vector search put first. That mattered because the
  reranker's fallback (when it fails, for example out of memory) was this fused order: the backup
  path was the worst configuration.
- **Fix: fuse BM25 only when it is confident**, meaning its best hit scores at least 1.25x its
  runner-up. A rare shared term (a code, a name) gives a clear winner; a paraphrase gives a flat
  list, which is dropped. The threshold was chosen on one generated handbook and confirmed on a
  second one with different facts (Hit@1 85.6% vector only, 68.9% plain RRF, 88.9% gated), and any
  value from 1.1 to 1.5 gave the same result. Hybrid without rerank went from 66.7% to 88.9% Hit@1
  and from 78.9% to 100% Hit@5.

Measured on a Windows laptop (CPU only, 7 GB RAM). The plain-RRF row was measured before the
models moved to ONNX Runtime; the rest are the current code.

### Memory: from 830 MB to under 512 MB (measured)

The first version ran both models on PyTorch (sentence-transformers) and peaked at 650 to 830 MB,
too much for free hosting. `app/models.py` now runs the same models on ONNX Runtime:
- embeddings match the PyTorch ones (cosine 0.999999), and reranker scores match to 3e-6;
- ONNX Runtime's full graph optimization pre-packs a second copy of the weights (+100 MB at load),
  so it uses the basic level, with no memory arena and small batches;
- the reranker uses int8 weights (23 MB instead of 86 MB), with the same Hit@1 and MRR above;
- PDFs are indexed one at a time when ingestion runs inside the API (`INGEST_CONCURRENCY=1`):
  two at once ran a 512 MB container out of memory.

Tested in Docker with a hard 512 MB limit and 1 CPU: seed the sample PDF, index a 10-page and the
40-page benchmark PDF, run all 360 benchmark searches plus requests through the Anthropic SDK. It
peaked at 474 MB with no out-of-memory kill. The cost is speed: reranking takes about 720 ms
instead of 435 ms. The image no longer installs PyTorch.

Rerun with `python eval/retrieval_benchmark.py --key <INTERNAL_API_KEY>` against a
running API; `CHAT_MODEL=fake` is enough, since it measures retrieval only.

### Answer quality (needs an API key)

`backend/eval/run_eval.py` scores answers: correctness, faithfulness (LLM judge), correct refusals,
latency and cost per question, with `--upload --judge --summarize`. Its seed set in
`eval/questions.csv` has 5 questions over the sample PDF (text, follow-up, chart, scanned page and
one with no answer).

## Cost

The default model is Claude Haiku 5.5, the cheapest Claude model: $0.10 per million input tokens
and $0.50 per million output tokens (Haiku 4.5 is $1 / $5). Each question makes 3 model calls
(reformulate, grade, answer), or 4–5 when it rewrites the search, and the API logs the token count
and cost of every question. Per-user caps (50 questions a day, 5 PDFs, 10 MB and 50 pages each)
bound what a public demo can spend. Set `CHAT_MODEL=fake` to run everything without a key.

With no `ANTHROPIC_API_KEY` on the server, the demo costs nothing to run: questions get
search-only answers unless the visitor adds their own key (sidebar → *API key*), which pays for
their own answers.

## Run it locally

Needs Python 3.12, Node 22 with pnpm, and Docker (for Postgres). Tesseract is optional (for scanned pages).

```bash
# 1. Postgres (port 5433, to avoid clashing with a local install)
docker run -d --name rag-postgres -e POSTGRES_USER=rag -e POSTGRES_PASSWORD=rag -e POSTGRES_DB=rag -p 5433:5432 postgres:17-alpine

# 2. API
cd backend
python -m venv .venv && .venv/Scripts/activate      # macOS/Linux: source .venv/bin/activate
pip install torch && pip install -r requirements-dev.txt
cp .env.example .env        # add ANTHROPIC_API_KEY, or set CHAT_MODEL=fake to try it without a key
uvicorn app.api:app --reload
python scripts/make_sample_pdf.py && python scripts/seed_samples.py   # public sample PDF

# 3. Inngest dev server (optional: without it, ingestion runs inside the API)
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest

# 4. Frontend
cd frontend
cp .env.example .env.local  # set AUTH_SECRET
pnpm install && pnpm db:migrate && pnpm dev   # http://localhost:3000
```

Or run the backend services with `docker compose up --build` (Postgres, Qdrant, Inngest and the API).

Tests: `cd backend && pytest` (offline). Frontend checks: `pnpm check && pnpm typecheck`.

Deploying: see [DEPLOY.md](DEPLOY.md). The free route is Vercel + Neon + Render (`render.yaml`) with no API key; the full setup adds Cloud Run, Qdrant Cloud, R2 and Inngest Cloud.

## Project layout

```
backend/
  app/
    api.py         FastAPI routes: documents, chat (JSON and SSE stream), usage, stats; auth and quotas
    ratelimit.py   sliding-window limits per user and per IP
    graph.py       LangGraph nodes and edges; streaming
    retrieval.py   hybrid search, RRF, reranking, parent pages
    citations.py   citation checks for full answers and token streams
    ingest.py      parse, OCR, chunk, embed, store
    vision.py      OCR, chart detection, page rendering, chart descriptions
    jobs.py        Inngest functions
    store.py       Qdrant and per-user BM25
    db.py          Postgres/SQLite: documents, query log, stats
    storage.py     local disk or S3/R2
    llm.py         model factory (server key or the visitor's own), token and cost tracking
    models.py      embedding and reranking models on ONNX Runtime
  eval/            questions.csv, run_eval.py (Hit@5, MRR, faithfulness, p95, cost)
  tests/           API, isolation, citation and streaming tests
  scripts/       seed_samples.py (public sample PDFs)
  Dockerfile
frontend/          Vercel chatbot template (Next.js, AI SDK, AI Elements, Auth.js, Drizzle)
  app/(chat)/api/chat/route.ts        streams the API's events as AI SDK UI messages
  app/(chat)/api/rag/...              upload, list, delete and page-image proxies
  components/chat/rag-citations.tsx   cited pages with hover preview and page viewer
  components/chat/rag-documents.tsx   document chips with processing status
  components/chat/api-key-dialog.tsx  your own API key and what it has spent
docker-compose.yml · render.yaml · DEPLOY.md · .github/workflows/
```

## Design choices

- **Chunk size 800 / overlap 120:** small enough for precise matches, with overlap so a sentence
  split across chunks still matches. Parent-page retrieval then gives the model the whole page, so
  small chunks don't starve it of context.
- **"Is a passage good enough?":** an LLM grader decides from the question and passages, with a
  single rewrite before refusing. Rewriting only when retrieval is weak keeps most questions to
  3 model calls.
- **If embedding fails halfway:** Inngest retries only the embed step; parsing and OCR results are
  already saved. Chunk ids are deterministic, so a retried store overwrites instead of duplicating.
- **At 10,000 PDFs:** move BM25 into the vector store (Qdrant sparse vectors) instead of per-user
  in-memory indexes, add contextual chunk headers, batch embedding on a GPU worker, and cache
  frequent questions.

## Bugs found in testing

- **Deleted PDFs could still be searched.** A PDF deleted while it was still processing could have
  its chunks written after the delete, and on several API instances a keyword index cached by
  chunk count alone survived a delete followed by an upload of the same size. Search now covers
  only documents the database lists as ready, and the keyword cache is keyed by that set.
- **Uploads blocked the server.** PDF parsing and the storage upload ran on the event loop, so one
  large upload stalled every request on that instance. They now run in a worker thread.
- **Open redirect in guest sign-in.** `/\evil.com` passed the "starts with one slash" check;
  backslashes are now rejected.
- **The reranker running out of memory failed the answer.** It now falls back to the hybrid order.
- **The landing page created guest accounts.** Prefetching the app's links signed in every visitor,
  bots included; prefetch is off for those links.

## Limitations

- Keyword search (BM25) is built in memory per user on each API instance; at scale it belongs in
  the vector store as sparse vectors.
- The first question after a cold start waits for the embedding and reranking models to load.
- OCR needs Tesseract installed (the Docker image has it).
- The retrieval benchmark is synthetic (one generated handbook); real documents will score
  differently. Answer quality and refusals have not been measured with a real model yet.
