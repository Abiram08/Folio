# Frontend

Next.js app built on the [Vercel Chatbot template](https://github.com/vercel/chatbot) (Apache-2.0):
AI SDK UI streaming, AI Elements components, Auth.js (guest and registered users) and Drizzle with Postgres
for chat history. It talks to the RAG API in `../backend` from the server only.

See the [project README](../README.md) for setup and [DEPLOY.md](../DEPLOY.md) for deployment.

| Variable | Purpose |
|---|---|
| `AUTH_SECRET` | Auth.js session secret |
| `POSTGRES_URL` | Postgres for users and chats (Neon in production) |
| `RAG_API_URL` | URL of the RAG API |
| `RAG_INTERNAL_KEY` | shared secret with the API (`INTERNAL_API_KEY` there) |
| `NEXT_PUBLIC_SITE_URL` | public URL, e.g. https://rag.yourdomain.com (optional) |
| `NEXT_PUBLIC_REPO_URL` | shows a "Source code" button in the header (optional) |
| `REDIS_URL` | per-IP rate limit and resumable streams (optional) |
