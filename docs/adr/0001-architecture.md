# Architecture Decision Record 0001 — RAG pipeline and persistence

Status: accepted · Date: 2026-11-26

## Context

DocuMind AI answers questions over user-uploaded PDFs. The first version is a
single-tenant deployment run by one team, with a hard requirement that every
answer is traceable to a page in a source document. The system must be
testable without network access and must not invent answers.

## Decisions

### 1. LangChain as an adapter layer only

`ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings` and `langchain-text-splitters` are used for
provider access and splitting. Retrieval, prompt assembly, citation handling and
streaming are written explicitly in `backend/app/services/`. This keeps the RAG
control flow readable, debuggable and unit-testable, and avoids hiding score
thresholds or metadata filters inside framework abstractions.

### 2. Page-aware token chunking

PDFs are split per page, then by tokens (default 512 / 64 overlap) using the
`cl100k_base` encoding. Page numbers are stored as chunk metadata so citations
can link to an exact page. Chunks smaller than `MIN_CHUNK_TOKENS` are dropped to
avoid embedding page headers and footers.

### 3. One Chroma collection with metadata filtering

A single collection (`documents`) uses cosine space. Each chunk carries
`document_id`, `filename`, `page`, `chunk_index` and `created_at` metadata.
Document-scoped questions use a `document_id` filter instead of separate
collections, which keeps deletes and re-indexing simple.

Chunk IDs are deterministic (`"{document_id}:{chunk_index}"`), so re-indexing a
document is idempotent: the old vectors are deleted, then upserted again.

Relevance is `1 - cosine_distance`. It is a ranking score, not a calibrated
confidence value, and is never shown to users as a percentage.

### 4. SQLite + SQLAlchemy 2 async + Alembic

Documents, ingestion jobs, conversations and messages live in SQLite through
`aiosqlite`. WAL mode and a busy timeout are enabled on connect. Alembic owns
the schema in every environment; the development app also calls
`create_all` for fast local iteration, production runs `alembic upgrade head`
from the container entrypoint.

### 5. Durable job table with a single in-process worker

Uploads create an `ingestion_jobs` row and return `202` immediately. One
in-process worker polls the table, marks jobs running, and reconciles
interrupted jobs at startup. This is deliberately simple: it survives restarts
and keeps the API responsive without Redis. The worker is the only component
that would need to change to move to a distributed queue.

### 6. SSE streaming with pre-stream validation

`POST /chat/stream` validates the conversation and documents *before* opening
the stream, so the client receives a normal `application/problem+json` response
for `404`, `409` and `503`. During the stream the server emits `meta`,
`sources`, `token`, `done` and `error` events. Citations are sent before the
answer so the UI can show sources while tokens arrive.

### 7. Citations are snapshots

Citations are persisted as JSON on the assistant message (filename, page,
chunk index, score, snippet). If a document is later deleted, historical
answers still show what they were grounded in, and links fail gracefully.

### 8. Security posture for the MVP

* Provider API keys stay server-side; the frontend only knows the API base URL.
* Optional `X-API-Key` for non-browser clients, compared with
  `secrets.compare_digest`.
* Uploads are size-limited at the ASGI layer (including chunked bodies), must
  start with `%PDF-`, and are stored under generated UUID filenames.
* Duplicate PDFs are rejected by SHA-256.
* Per-IP sliding-window rate limits protect chat and upload endpoints. They are
  process-local and intended for a single instance.
* Prompt injection is mitigated, not solved: the system prompt marks document
  text as untrusted, and answers are restricted to retrieved context.

## Consequences

* Single-process worker means horizontal scaling requires an external queue.
* SQLite is fine for one instance; a shared Postgres would be needed for
  multiple replicas.
* No OCR: scanned PDFs are rejected with a clear error instead of silently
  producing empty answers.
* No accounts or per-user isolation; the optional API key is deployment-level
  only.
