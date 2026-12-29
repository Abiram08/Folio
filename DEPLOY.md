# Deploying the live demo

## Free route: Vercel + Neon + Render, no API key

Costs nothing and needs no credit card. The API runs with no Anthropic key: visitors get
search-only answers, or add their own key in the sidebar for written answers (their account pays).

```
Vercel: Next.js ── Neon Postgres (users, chats)
   │  x-internal-key + user id (+ the visitor's own key, if set)
   ▼
Render free web service (Docker, 512 MB): FastAPI, SQLite, local Qdrant, files under /tmp
```

The API fits in 512 MB because the models run on ONNX Runtime, not PyTorch (`app/models.py`).

1. **Secrets:** `openssl rand -hex 32` for `INTERNAL_API_KEY` (= `RAG_INTERNAL_KEY` on Vercel) and
   `openssl rand -base64 32` for `AUTH_SECRET`.
2. **API on Render:** sign in with GitHub → **New → Blueprint** → pick this repo. It reads
   `render.yaml`, asks for `INTERNAL_API_KEY`, and builds the Docker image (about 10 minutes the first
   time). Then `https://folio-api-xxxx.onrender.com/health` returns `"ok": true`.
3. **Database:** create a Neon project and copy its connection string (or add Neon from Vercel →
   Storage in the next step, which sets `POSTGRES_URL` for you).
4. **Frontend on Vercel:** sign in with GitHub → **Add New → Project** → import the repo,
   **Root Directory `frontend`**. Set `AUTH_SECRET`, `POSTGRES_URL`, `RAG_API_URL` (the
   `onrender.com` URL) and `RAG_INTERNAL_KEY`. Deploy.

Trade-offs: a free Render service sleeps after 15 minutes without requests, and the first request
after that waits about a minute while it starts. It keeps uploads under `/tmp`, so they're wiped on
every restart; the sample PDF is re-indexed at each start (`SEED_SAMPLE=1`). For persistence, set
`DATABASE_URL`, `QDRANT_URL`/`QDRANT_API_KEY` and `S3_*` on the service and the API keeps nothing
locally. To answer without visitors' keys, set `ANTHROPIC_API_KEY` too.

## Full route: Cloud Run, Qdrant Cloud, R2, Inngest

The finished setup:

```
rag.yourdomain.com  (Cloudflare DNS, CNAME)
        │
        ▼
Vercel: Next.js frontend ── Neon Postgres (users, chats, documents, query logs)
        │  server-to-server, x-internal-key + user id
        ▼
Google Cloud Run: FastAPI API (Docker) ── Qdrant Cloud (vectors)
        ▲                               └─ Cloudflare R2 (PDFs, page images, step files)
        │
Inngest Cloud (durable ingestion steps, retries)
```

The browser only talks to Vercel. The API is reachable on its Cloud Run URL, but every `/v1`
route needs the internal key, so nobody can call it without going through the signed-in frontend.

Order: accounts and keys (step 1), API (step 2), Inngest (step 3), frontend (step 4), domain (step 5),
sample PDF (step 6). Budget about an hour the first time.

---

## 1. Accounts and keys

| Service | What to create | Values you'll need |
|---|---|---|
| **Anthropic Console** | An API key. Set a monthly spend limit under Billing (e.g. $5). | `ANTHROPIC_API_KEY` |
| **Neon** (free plan) | A project. You can also create it from Vercel → Storage → Neon, which sets `POSTGRES_URL` on the frontend for you. | the `postgresql://...` connection string |
| **Qdrant Cloud** (free cluster) | A cluster and an API key. | `QDRANT_URL` (https://...:6333), `QDRANT_API_KEY` |
| **Cloudflare R2** | A bucket (e.g. `rag-demo`), then R2 → Manage API tokens → *Object Read & Write* for that bucket. | `S3_BUCKET`, `S3_ENDPOINT_URL` (`https://<account_id>.r2.cloudflarestorage.com`), `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY` |
| **Inngest Cloud** (free plan) | An account; keys come in step 3. | `INNGEST_EVENT_KEY`, `INNGEST_SIGNING_KEY` |
| **Google Cloud** | A project with billing enabled (Cloud Run has a monthly free allowance; check current pricing). Install the `gcloud` CLI. | project id |

Generate the shared secret between the frontend and the API, and the frontend's auth secret:

```bash
openssl rand -hex 32      # RAG_INTERNAL_KEY / INTERNAL_API_KEY (same value on both sides)
openssl rand -base64 32   # AUTH_SECRET (frontend only)
```

## 2. API on Google Cloud Run

The image bakes in the embedding and reranking models (ONNX) and installs Tesseract. It runs in
512 MB; give it **1 GiB** on Cloud Run for headroom with several requests at once.

```bash
cd backend
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com

# Build in the cloud and deploy (first deploy takes ~10 minutes)
gcloud run deploy rag-api --source . --region us-central1 \
  --memory 1Gi --cpu 1 --concurrency 8 --timeout 300 --cpu-boost \
  --min-instances 0 --max-instances 2 --allow-unauthenticated \
  --set-env-vars "APP_ENV=production,CHAT_MODEL=anthropic:claude-haiku-5-5,INNGEST_DEV=0,USE_INNGEST=1,S3_REGION=auto" \
  --set-env-vars "S3_BUCKET=rag-demo,S3_ENDPOINT_URL=https://ACCOUNT_ID.r2.cloudflarestorage.com,QDRANT_URL=https://xxxx.cloud.qdrant.io:6333" \
  --set-env-vars "MAX_QUESTIONS_PER_DAY=30,MAX_DOCS_PER_USER=3,MAX_PAGES_PER_PDF=30,MAX_VISION_PAGES=3"
```

Put the secrets in as secrets, not plain env vars (Secret Manager), or for a quick start:

```bash
gcloud run services update rag-api --region us-central1 --update-env-vars \
"ANTHROPIC_API_KEY=...,INTERNAL_API_KEY=...,DATABASE_URL=postgresql://...,QDRANT_API_KEY=...,S3_ACCESS_KEY_ID=...,S3_SECRET_ACCESS_KEY=...,INNGEST_EVENT_KEY=...,INNGEST_SIGNING_KEY=..."
```

Check it: `curl https://rag-api-xxxx.run.app/health` should return `"storage":"s3","vector_store":"qdrant-server"`.

> `--min-instances 0` costs nothing when idle, but the first request after a quiet period waits
> 15–30 s while the container starts and loads the models. Set `--min-instances 1` before a demo
> or interview so it's instant (that instance is billed while it runs).

Any Docker host with 512 MB of RAM or more works instead (Render, Railway, Fly.io): use the same image and env vars.

## 3. Inngest Cloud

1. In Inngest, open your production environment → Apps → **Sync new app** →
   `https://rag-api-xxxx.run.app/api/inngest`.
2. Copy the **Event key** and **Signing key** into the API's env vars (step 2) and redeploy.
3. Upload a PDF later and watch its run in Inngest: each step (parse, ocr, find-pictures,
   describe-pictures, embed, store) shows separately, with retries.

## 4. Frontend on Vercel

1. Push this repo to GitHub.
2. Vercel → Add New Project → import the repo → **Root Directory: `frontend`**.
3. Storage → Create → **Neon** (or paste your Neon URL as `POSTGRES_URL`).
4. Environment variables:

   | Name | Value |
   |---|---|
   | `AUTH_SECRET` | from step 1 |
   | `POSTGRES_URL` | set by the Neon integration |
   | `RAG_API_URL` | `https://rag-api-xxxx.run.app` |
   | `RAG_INTERNAL_KEY` | same value as the API's `INTERNAL_API_KEY` |

5. Deploy. The build runs the database migrations first (`pnpm build`), so the chat tables are
   created automatically. The API creates its own `rag_*` tables, and may use the same Neon database.

Optional: add Upstash Redis from Vercel → Storage and set `REDIS_URL` for per-IP rate limiting
and resumable streams.

## 5. Your subdomain on Cloudflare

1. Vercel → Project → Settings → **Domains** → add `rag.yourdomain.com`. Vercel shows the record to create.
2. Cloudflare → your domain → **DNS** → Add record:
   - Type `CNAME`, Name `rag`, Target `cname.vercel-dns.com`
   - **Proxy status: DNS only (grey cloud)**, so Vercel can issue the HTTPS certificate and serve the site directly.
3. Wait a minute; Vercel's domain page turns green and `https://rag.yourdomain.com` loads.

## 6. Load the sample PDF

So visitors can try it without uploading anything:

```bash
cd backend
API_URL=https://rag-api-xxxx.run.app INTERNAL_API_KEY=... python scripts/seed_samples.py eval/sample.pdf
```

Add your own public PDFs the same way (pick documents that are free to share).

## 7. After launch

- **Usage and cost:** `GET /v1/stats` on the API (with the internal key) returns p50/p95 latency,
  average cost per question, refusal rate and rewrite rate for the last 7 days.
- **Logs:** Cloud Run → Logs. Every request and answer is one JSON line (latency, tokens, cost).
- **Limits:** each user gets `MAX_QUESTIONS_PER_DAY` questions and `MAX_DOCS_PER_USER` PDFs; the
  frontend also caps messages per hour (`frontend/lib/ai/entitlements.ts`).
- **Costs to expect** with Claude Haiku 5.5: about $0.001–0.003 per question and a few cents per
  PDF with charts. Everything else stays on free plans at demo traffic.
- **Evaluation in CI:** add `RAG_API_URL`, `RAG_INTERNAL_KEY` and `ANTHROPIC_API_KEY` as GitHub
  secrets, then run the *Evaluation* workflow from the Actions tab.
