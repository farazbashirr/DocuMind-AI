## DocuMind AI — OpenAI to Google Gemini Migration: Final Report

### 1. Changed Files

**Modified source files:**
- `backend/app/core/config.py` — Added `LLM_PROVIDER`, `EMBEDDING_PROVIDER`, `GOOGLE_API_KEY` fields; provider-aware validation, API key properties, `provider_configured` property, `openai_configured` backward-compatible alias; production key validation; `embedding_dimensions` range validator (production only).
- `backend/app/integrations/llm.py` — Rewritten as provider-aware factory: `ChatGoogleGenerativeAI` for Google, `ChatOpenAI` for OpenAI; returns `None` when key missing.
- `backend/app/integrations/embeddings.py` — Rewritten as provider-aware factory: `GoogleGenerativeAIEmbeddings` with `output_dimensionality` for Google, `OpenAIEmbeddings` for OpenAI; returns `None` when key missing.
- `backend/app/integrations/vectorstore.py` — Added `embedding_provider` to `VectorStore.__init__`/`create`; `_check_metadata()` now also compares `embedding_provider` alongside model and dimensions; schema_version bumped to `2`; provider mismatch raises `embedding_mismatch` error.
- `backend/app/main.py` — Passes `embedding_provider` into `VectorStore.create`; worker warning message provider-aware.
- `backend/app/api/routes/health.py` — Readiness gates on `settings.provider_configured` (LLM + embedding key present); `openai_configured` field kept as backward-compatible alias in response.
- `backend/app/services/chat.py` — All `OPENAI_API_KEY` error messages replaced with provider-aware version mentioning both `GOOGLE_API_KEY` and `OPENAI_API_KEY`.
- `backend/app/services/ingestion.py` — `OPENAI_API_KEY` error messages replaced with provider-aware version; metadata now stores `embedding_provider` alongside `embedding_model`.
- `backend/app/services/retrieval.py` — `OPENAI_API_KEY` error message replaced with provider-aware version.
- `backend/app/core/logging.py` — Added `"google"`, `"google_genai"` to noisy loggers list.
- `backend/pyproject.toml` — Test marker updated from `OPENAI_API_KEY` to `provider API key`.
- `backend/requirements.txt` — `langchain-google-genai==4.5.3` added; `tenacity` pinned to `9.1.4` (compatible with all `google-genai` 3.x releases).

**New scripts:**
- `scripts/check_providers.py` — Manual provider connectivity check (`--provider google` or `--provider openai`); prints model/dimension status, never exposes API key; replaces `scripts/check_openai.py` (removed).
- `scripts/reindex.py` — Added `--recreate` flag to drop and recreate the vector collection before re-indexing (prevents OpenAI/Gemini vector mixing).

**Modified config/docs:**
- `.env.example` — Provider selection block (`LLM_PROVIDER=google`, `EMBEDDING_PROVIDER=google`, `GOOGLE_API_KEY=`), model defaults (`gemini-2.5-flash`, `gemini-embedding-001`, `1536`); OpenAI key optional as fallback.
- `README.md` — All OpenAI references replaced with Google Gemini; quickstart updated; configuration table updated with provider variables and Gemini model notes; free-tier/rate-limit guidance; embedding migration & re-indexing instructions; connectivity check command; privacy guidance.
- `docs/adr/0001-architecture.md` — Provider terminology updated (`ChatGoogleGenerativeAI`/`GoogleGenerativeAIEmbeddings`); provider API keys noted as server-side only.

**Modified tests:**
- `backend/tests/conftest.py` — `google_api_key` added to `settings_factory` default values.
- `backend/tests/api/test_health.py` — `test_ready_without_openai_key` renamed to `test_ready_without_provider_keys`; asserts `openai_configured` via backward-compatible alias.
- `backend/tests/api/test_chat.py` — `test_chat_requires_configuration` updated for new settings keys.
- `backend/tests/unit/test_vectorstore.py` — `embedding_provider` parameter added to `VectorStore.create` calls; new `test_rejects_embedding_provider_mismatch` test.
- `backend/tests/unit/test_providers.py` — New file with 11 tests: provider factories, configurable models, missing-key degradation, production key validation, dimension range validation, `provider_configured` property.
- `backend/tests/unit/test_retrieval.py` — `embedding_provider` added to `VectorStore.create` call.

**Removed files:**
- `scripts/check_openai.py` — Replaced by `scripts/check_providers.py`.

### 2. Provider Architecture

The application is now **provider-agnostic** via config-driven factories:

- **`LLM_PROVIDER`** (`google`/`openai`, default `google`) selects the chat model factory.
- **`EMBEDDING_PROVIDER`** (`google`/`openai`, default `google`) selects the embedding factory.
- **`GOOGLE_API_KEY`** (or `GEMINI_API_KEY`) is the credential when the selected provider is Google.
- **`OPENAI_API_KEY`** is optional; only required when a provider is explicitly set to `openai`.
- The `provider_configured` property is `True` only when **both** the LLM and embedding providers have their respective keys configured.
- The `openai_configured` field in `ReadyResponse` is preserved as a backward-compatible alias (`True` when `OPENAI_API_KEY` is present, regardless of selected provider).
- The Chroma compatibility guard now checks `embedding_provider` in metadata, preventing accidental mixing of OpenAI and Gemini vectors.

### 3. Gemini Models and Embedding Dimensions

- **Chat model:** `gemini-2.5-flash` (configurable via `CHAT_MODEL`).
- **Embedding model:** `gemini-embedding-001` (configurable via `EMBEDDING_MODEL`).
- **Embedding dimensions:** `1536` (configurable via `EMBEDDING_DIMENSIONS`).
  - `gemini-embedding-001` supports Matryoshka truncation; 1536 is a recommended size that balances quality and storage.
  - Chroma cosine space ignores vector magnitude, so ranking is consistent across dimensions.
  - Production validation ensures `128 <= dimensions <= 3072` when provider is `google`.
- **Backward compatibility:** OpenAI models remain selectable by setting `LLM_PROVIDER=openai` and `EMBEDDING_PROVIDER=openai` with a valid `OPENAI_API_KEY`.

### 4. Updated `.env.example`

```env
# Provider selection (google is the default)
LLM_PROVIDER=google
EMBEDDING_PROVIDER=google

# Google Gemini API key. Required when LLM_PROVIDER or EMBEDDING_PROVIDER is "google".
# Get it from Google AI Studio (https://aistudio.google.com/app/apikey).
# Server-side only - never expose in the frontend.
GOOGLE_API_KEY=

# OpenAI API key. Only required when a provider is set to "openai"; optional fallback.
# OPENAI_API_KEY=sk-...

# Model IDs are configurable so they can be changed without code edits.
CHAT_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIMENSIONS=1536
```

**Note for the user:** Their existing `.env` has `GEMINI_API_KEY` set but retains OpenAI model IDs (`gpt-4.1-mini`, `text-embedding-3-small`). Since the default providers are `google`, the model IDs in `.env` should be updated to the Gemini defaults (`gemini-2.5-flash`, `gemini-embedding-001`) or the provider should be set to `openai` if retaining OpenAI models.

### 5. Test Results

- **Backend tests:** 61 passed, 0 failed (89% coverage across 18 files).
- **Ruff check:** All clean (E501/F82/BLE001 S110 issues in `scripts/` resolved; 1 file reformatted).
- **Ruff format:** All clean (1 file reformatted during initial run, now consistent).
- **Mypy:** Success — no issues in 40 source files.

### 6. Connectivity Test Command

After adding the Gemini API key to `.env`:

```bash
cd backend
.venv/bin/python scripts/check_providers.py --provider google
```

This makes a real (low-cost) Gemini API call and prints only:
```
embeddings ok: provider=google model=gemini-embedding-001 dimensions=1536
chat ok: provider=google model=gemini-2.5-flash response=OK
```

Never prints the API key.

### 7. API Key Setup Instructions

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey) and create an API key.
2. Add it to `.env` as `GOOGLE_API_KEY=your-key-here` (or `GEMINI_API_KEY=your-key-here`; both are supported by `langchain-google-genai`).
3. Keep the key server-side only; the frontend never receives it.
4. If retaining OpenAI models for any reason, set `LLM_PROVIDER=openai` and `EMBEDDING_PROVIDER=openai` alongside `OPENAI_API_KEY`.

### 8. Unresolved Issues / Notes

- **`.env` model IDs:** The user's existing `.env` has OpenAI model IDs (`gpt-4.1-mini`, `text-embedding-3-small`) while the default providers are `google`. To use Gemini out of the box, update `CHAT_MODEL=gemini-2.5-flash` and `EMBEDDING_MODEL=gemini-embedding-001` in `.env` (or set `LLM_PROVIDER=openai`/`EMBEDDING_PROVIDER=openai` to keep using OpenAI with a valid key).
- **Free-tier rate limits:** Google Gemini free tier has quotas that vary by model and can change; 429 errors are possible. The application retries per `LLM_MAX_RETRIES` and surfaces `503 llm_unavailable` if exhausted. No "unlimited free tier" claim is made.
- **Existing Chroma data:** Vector collections built with OpenAI embeddings must be rebuilt when migrating to Gemini: `../.venv/bin/python ../scripts/reindex.py --recreate`. The collection guard now prevents mixing provider vectors.
- **`tenacity` pin:** `tenacity==9.1.4` is required for compatibility with `google-genai>=3.3.0,<2.0.0` used by `langchain-google-genai==4.5.3`. Upgrading tenacity may break the Gemini integration.

### Summary

The migration from OpenAI to Google Gemini is **complete** from a code architecture perspective. All 61 backend tests pass, Ruff and mypy are clean, and the frontend requires no changes. The application is now provider-agnostic: Google Gemini is the default, OpenAI remains selectable as a fallback, and all API contracts, SSE streaming, RAG flow, and UI are preserved.