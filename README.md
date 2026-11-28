# DocuMind AI

Upload PDFs, ask questions, and get answers grounded in the documents — with
page-level citations and streaming responses.

A single-instance, single-tenant RAG application: FastAPI + LangChain + Google Gemini +
ChromaDB on the backend, React + TypeScript + Vite + Tailwind on the frontend.

## Features

- **PDF ingestion** — page-aware token chunking, duplicate detection by SHA-256,
  background indexing with retry, clear failures for encrypted or scanned PDFs.
- **Grounded answers** — retrieval is filtered by a relevance threshold; when
  nothing relevant is found the model is not called and the app says so.
- **Streaming chat** — Server-Sent Events with citations sent before the answer
  so sources appear immediately. Stop mid-answer without losing the partial text.
- **Citations** — every answer stores a snapshot of the source chunks (filename,
  page, snippet) with links that open the PDF at the right page.
- **Document scope** — ask across all indexed documents or a selected subset.
- **Conversation history** — persisted server-side, renameable and deletable.
- **Operational basics** — request IDs, structured JSON logs, `problem+json`
  errors, health/readiness probes, upload size limits, optional API key, and
  per-IP rate limits for chat and uploads.

## Architecture

```
frontend (React SPA)
   │  /api/v1  (nginx proxy in Docker, Vite proxy in dev)
   ▼
FastAPI ── routes ── services ── repositories
   │         │           │
   │         │           ├── SQLite (documents, jobs, conversations, messages)
   │         │           ├── Chroma (vectors + page metadata)
   │         │           └── Google Gemini (embeddings, chat)
   │         └── ingestion worker (in-process, DB-backed job queue)
   └── local storage (uploaded PDFs, UUID filenames)
```

Key decisions and trade-offs are documented in
[`docs/adr/0001-architecture.md`](docs/adr/0001-architecture.md).

### Layout

```
backend/
  app/
    api/            routes + dependencies
    core/           config, logging, errors, middleware, security
    db/             SQLAlchemy models and session
    integrations/   LLM + embedding provider adapters and Chroma
    repositories/   queries
    schemas/        request/response models
    services/       pdf, chunking, retrieval, prompts, chat, ingestion
    workers/        ingestion worker
  alembic/          migrations
  tests/            unit, api, integration
frontend/
  src/
    app/            shell, theme, 404
    components/ui/  primitives
    features/       documents, chat, conversations
    lib/            API client, SSE parser, utils
  tests/            unit + component tests
scripts/            reindex, provider connectivity check
```

## Quickstart

The local development workflow below is the primary setup. The Docker instructions
later in this document are provided for reference but are **unverified** in this
release preparation (Docker was unavailable in the verification environment).

### Prerequisites

- Python 3.14
- Node.js 24
- A Google Gemini API key

### 1. Environment

```bash
cp .env.example .env
# edit .env and set GOOGLE_API_KEY
```

Backend settings are read from the repository root `.env`. Frontend settings
live in `frontend/.env` and only contain the public API base URL.

### 2. Backend

```bash
python -m venv .venv
.venv/bin/pip install -r backend/requirements-dev.txt

cd backend
../.venv/bin/alembic upgrade head
../.venv/bin/uvicorn app.main:app --reload
```

API docs: <http://127.0.0.1:8000/docs>

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

App: <http://localhost:5173> — Vite proxies `/api` to `127.0.0.1:8000`.

## Configuration

All backend variables are documented in [`.env.example`](.env.example). The
most important ones:

| Variable | Default | Notes |
| --- | --- | --- |
| `LLM_PROVIDER` | `google` | `google` (Gemini) or `openai`. |
| `EMBEDDING_PROVIDER` | `google` | `google` (Gemini) or `openai`. |
| `GOOGLE_API_KEY` | — | Required when a provider is `google`. Server-side only. |
| `OPENAI_API_KEY` | — | Required when a provider is `openai`; optional fallback. |
| `CHAT_MODEL` | `gemini-2.5-flash` | Any chat model your key can access. |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Changing it requires a re-index. |
| `EMBEDDING_DIMENSIONS` | `1536` | Must match the model and the collection. |
| `CHUNK_SIZE_TOKENS` | `512` | Overlap must be smaller. |
| `RETRIEVAL_TOP_K` | `8` | Max chunks passed to the model. |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.25` | Minimum `1 - cosine distance`. |
| `MAX_UPLOAD_MB` | `25` | Enforced before multipart parsing. |
| `API_KEY` | empty | When set, clients must send `X-API-Key`. |
| `WORKER_ENABLED` | `true` | Disable to run the API without ingestion. |
| `DOCS_ENABLED` | auto | Serve `/docs` and `/openapi.json`. Defaults on outside production, off in production. |
| `CORS_ORIGINS` | `http://localhost:5173` | Comma-separated or JSON list. In production only absolute HTTPS origins are accepted and wildcards are rejected. |
| `TRUSTED_PROXY_IPS` | (empty) | Comma-separated list of trusted proxy IPs. When set, X-Forwarded-For header is only trusted if the request originates from one of these IPs. Prevents spoofing while supporting reverse proxy deployments. |

In `production` the app refuses to start without the selected provider's API key,
with a wildcard or non-HTTPS CORS origin, or with `DEBUG=true`. Interactive API
docs are disabled by default in production (`DOCS_ENABLED=true` opts in).

## Google Gemini

### API key

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey) and create an
   API key.
2. Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` to that key.
3. Keep the key server-side only. The frontend never receives it, and it must not
   be committed to version control.

### Models

| Setting | Default | Notes |
| --- | --- | --- |
| `CHAT_MODEL` | `gemini-2.5-flash` | Gemini Flash for answer generation. Configurable. |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Text embeddings for retrieval. Configurable. |
| `EMBEDDING_DIMENSIONS` | `1536` | `gemini-embedding-001` outputs 3072 dims by default and supports Matryoshka truncation to 1536. |

### Free-tier and rate limits

Google Gemini's free tier has rate limits that vary by model and can change.
It is **not** unlimited. When a limit is hit the API returns `429`; the
application retries according to `LLM_MAX_RETRIES` and surfaces a
`503 llm_unavailable` error if retries are exhausted. See the
[Gemini pricing page](https://ai.google.dev/gemini-api/docs/pricing) for current
limits.

### Embedding migration and re-indexing

`gemini-embedding-001` vectors are incompatible with OpenAI vectors. Changing the
embedding provider, model, or dimensions requires rebuilding the Chroma index:

```bash
cd backend
../.venv/bin/python ../scripts/reindex.py --recreate
# add --include-failed to retry failed documents too
```

The collection stores its embedding provider, model, and dimensions and refuses
to start on a mismatch, so a stale index fails loudly instead of returning mixed
or garbage results.

### Connectivity check

Make a real (low-cost) call to the selected provider to verify the key works:

```bash
cd backend
../.venv/bin/python ../scripts/check_providers.py --provider google
```

This prints only the model name, embedding dimension, and status — never the API key.

## API

Base path: `/api/v1`

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness (no dependencies). |
| `GET` | `/ready` | Checks database, vector store and provider config. |
| `POST` | `/documents` | Upload a PDF (`multipart/form-data`, field `file`) → `202`. |
| `GET` | `/documents` | List with `status`, `q`, `limit`, `offset`. |
| `GET` | `/documents/{id}` | Document detail. |
| `DELETE` | `/documents/{id}` | Remove file, vectors and row. |
| `POST` | `/documents/{id}/retry` | Re-queue a failed document. |
| `GET` | `/documents/{id}/file` | Serve the stored PDF inline. |
| `POST` | `/chat` | Non-streaming answer. |
| `POST` | `/chat/stream` | SSE: `meta`, `sources`, `token`, `done`, `error`. |
| `GET` | `/conversations` | Recent conversations. |
| `GET` | `/conversations/{id}` | Conversation with messages. |
| `PATCH` | `/conversations/{id}` | Rename. |
| `DELETE` | `/conversations/{id}` | Delete. |

Errors use `application/problem+json` with a stable `code`, a human `detail`
and the request's `request_id`.

## Testing

```bash
# backend — unit, API and ingestion tests; no network calls
cd backend
../.venv/bin/pytest --cov=app --cov-report=term-missing
../.venv/bin/ruff check app tests
../.venv/bin/mypy

# frontend — SSE parser, API client, utils, components
cd frontend
npm test
npm run lint
npm run build
```

The backend suite uses deterministic fake embeddings and a fake chat model, so
it runs offline. A provider is only exercised by
`scripts/check_providers.py`, which is manual and makes a real (low-cost) API call.

`scripts/smoke.sh` boots the API against a throwaway database, applies
migrations and checks the health/readiness probes end to end.

## Docker (unverified)

Docker was unavailable in the release-preparation environment, so this Compose
setup has **not been verified**. Use the local quickstart above as the primary
setup. The Compose files are included for review and must be validated with a
real Docker daemon before deployment.

```bash
cp .env.example .env   # set GOOGLE_API_KEY
docker compose up --build
```

- App: <http://localhost:8080>
- A one-shot root-owned `data-init` container reuses the backend image to change
  ownership of the `documind-data` volume to UID/GID `10001` before the non-root
  backend starts. This is intended to make fresh named volumes writable by the
  app user; it has not been tested here. No new application dependency is added.
- Migrations run automatically on backend start.
- Data (SQLite + Chroma + uploads) lives in the `documind-data` volume.
- nginx proxies `/api` to the backend and disables buffering for SSE.
- **Docker verification status: unverified.**

## Operational notes

- **Backup and restore is manual:** see [`docs/BACKUP_RESTORE.md`](docs/BACKUP_RESTORE.md).
  There is no automatic backup scheduler or tested automated recovery path.
- **Known dependency risks:** see [`docs/SECURITY_CHROMADB.md`](docs/SECURITY_CHROMADB.md).
- **Re-index** after changing the embedding provider, model, or chunking settings:

  ```bash
  cd backend
  # Drop the old collection first so OpenAI and Gemini vectors are never mixed.
  ../.venv/bin/python ../scripts/reindex.py --recreate
  # add --include-failed to retry failed documents too
  ```

  The collection stores its embedding provider, model, and dimensions and refuses
  to start on a mismatch, so a stale index fails loudly instead of returning garbage.

- **Logs** are human-readable by default and JSON when `LOG_JSON=true`
  (automatic in production). Every response carries `X-Request-ID`.

- **Timeouts are soft deadlines.** `LLM_TIMEOUT_SECONDS`,
  `LLM_STREAMING_TIMEOUT_SECONDS`, `EMBEDDING_TIMEOUT_SECONDS` and
  `INGESTION_JOB_TIMEOUT_SECONDS` cancel waiting work, but blocking PDF threads
  are not forcibly terminated and an in-flight ChromaDB write is allowed to
  finish before a job timeout is reported. A slow operation can therefore run
  past its configured deadline; this is intentional to keep indexes consistent.

- **Scaling**: one in-process ingestion worker and SQLite mean a single backend
  instance. Multiple replicas require a shared database and an external job
  queue; the job table and service boundaries are designed for that swap.

## Limitations

- **Single instance, single tenant.** One backend process, one SQLite database,
  one local Chroma index and one local upload directory. There is no multi-tenant
  or multi-user isolation and no production multi-replica support.
- **No browser-usable authentication.** There are no user accounts, logins,
  sessions or per-user authorization. `API_KEY` is intended for server-to-server
  or other non-browser clients; the browser SPA cannot keep it secret. Do not
  expose this app to untrusted users.
- **No OCR.** Text-based PDFs only; scanned or image-only documents are not
  supported.
- **Soft timeouts only.** Deadlines cancel waiting work but do not forcibly stop
  blocking threads or an in-flight ChromaDB write. See the operational note
  above for the affected settings and consistency trade-off.
- **Manual backup and recovery.** Backup is a documented manual procedure; no
  scheduler or automated restore is provided. See
  [`docs/BACKUP_RESTORE.md`](docs/BACKUP_RESTORE.md).
- **Docker deployment is unverified.** Docker was unavailable during release
  preparation; the Compose configuration has not been run or validated here.
- Rate limits are in-memory and per process; they reset on restart and are not
  shared across replicas.
- Retrieval quality depends on the embedding model and chunking; the score
  threshold is a ranking cutoff, not a confidence guarantee.
- The app cites sources and instructs the model to refuse when context is
  missing, but answers should still be verified for high-stakes use.
