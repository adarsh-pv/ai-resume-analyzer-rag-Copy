# AI Resume Analyzer & Document RAG Assistant

An authenticated, full-stack document intelligence workspace combining a **rubric-based AI Resume Analyzer** and a **PostgreSQL + `pgvector` RAG Chatbot**, built with **Python, FastAPI, SQLAlchemy, Alembic, LangChain, OpenAI API, PostgreSQL + `pgvector`, and React + TypeScript + Vite**.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Features](#2-features)
3. [Technology Stack](#3-technology-stack)
4. [Architecture Overview](#4-architecture-overview)
5. [Project Folder Structure](#5-project-folder-structure)
6. [Prerequisites](#6-prerequisites)
7. [Local Setup Instructions](#7-local-setup-instructions)
8. [Environment Variable Configuration](#8-environment-variable-configuration)
9. [Docker Compose & PostgreSQL + pgvector Setup](#9-docker-compose--postgresql--pgvector-setup)
10. [Alembic Database Migrations](#10-alembic-database-migrations)
11. [Backend Startup](#11-backend-startup)
12. [Frontend Startup](#12-frontend-startup)
13. [User Registration & Login](#13-user-registration--login)
14. [Development Mock Mode (`MOCK_AI=true`) & Limitations](#14-development-mock-mode-mock_aitrue--limitations)
15. [Real OpenAI Integration Requirements](#15-real-openai-integration-requirements)
16. [Running Backend & Frontend Tests](#16-running-backend--frontend-tests)
17. [Security Notes](#17-security-notes)
18. [Known Limitations & Future Improvements](#18-known-limitations--future-improvements)

---

## 1. Project Overview

This application provides a shared ingestion pipeline where authenticated users can upload resumes, job descriptions, technical PDFs, project reports, or general text documents. Uploaded documents are validated, parsed, chunked, and indexed into PostgreSQL with `pgvector` HNSW indexes, powering:

- **Resume Analyzer:** Structured evaluation of resumes (optionally compared against an uploaded job description) using a transparent five-criterion rubric.
- **Document RAG Chatbot:** Multi-turn question answering grounded in retrieved `pgvector` chunks with transparent source citation metadata.

---

## 2. Features

- **User Authentication & Ownership Isolation:** JWT (`HS256`) registration, login, and `/auth/me` session verification; every document, resume analysis, and chat session is scoped strictly to its authenticated owner.
- **Document Ingestion Pipeline:** Supports `.pdf`, `.docx`, `.txt`, and `.md` uploads with streaming byte-limit enforcement, file-signature checks, path-traversal sanitization, SHA-256 hashing, scanned PDF detection (`needs_ocr`), and embedding model/dimension tracking.
- **Rubric Resume Dashboard:** Deterministic Python scoring (0–100 summed from 5 × 20 criteria), skills extraction, gap analysis against a target job description, improvement rewrites, ATS-readiness notes, mock/real cache isolation, and explicit resume/JD input truncation visibility (`24,000` / `12,000` character limits).
- **Grounded RAG Chat:** `pgvector` cosine distance retrieval with HNSW iterative scan (`strict_order` + `ef_search` fallback), `NaN`/zero-norm vector rejection, context-aware follow-up query construction, conversation session management, and explicit differentiation between **retrieved context** chunks and chunks **explicitly referenced** in the answer.
- **Development Mock AI Mode:** Deterministic offline mock providers (`MOCK_AI=true`) for exercising database, API, and UI workflows without OpenAI API credits.

---

## 3. Technology Stack

- **Backend:** Python 3.10+, FastAPI, SQLAlchemy 2, Alembic, Pydantic v2, LangChain, OpenAI SDK, `pypdf`, `docx2txt`, `tenacity`
- **Database & Vector Store:** PostgreSQL 16 + `pgvector` (0.8+ HNSW iterative scan supported)
- **Frontend:** React 18, TypeScript 5, Vite 5, `lucide-react`
- **Testing:** `pytest`, `httpx`, Node.js built-in test runner (`node --test` + `esbuild`)
- **Infrastructure:** Docker Compose

---

## 4. Architecture Overview

1. **Ingestion (`documents`, `document_chunks`):** Validates payloads in memory via streaming chunk reads, stores files safely under `UPLOAD_DIR` (`0o700` dir / `0o600` file), extracts page-aware text, chunks with `RecursiveCharacterTextSplitter`, embeds chunks, validates finite non-zero vectors, and persists rows atomically with rollback cleanup.
2. **Resume Analyzer (`resume_analyses`):** Reuses stored `Document.raw_text` (no re-parsing), applies prompt-injection boundaries (`<untrusted_document_content>`), computes deterministic totals and unique skill counts in Python, caches results per `(document_id, job_description_id, is_mock, model_name)`, and reports text truncation metadata.
3. **RAG Chatbot (`chat_sessions`, `chat_messages`):** Loads recent session history, rewrites follow-up queries (via OpenAI in real mode or deterministic context expansion in mock/fallback mode), queries `pgvector` inside a transaction-scoped HNSW scan (`SET LOCAL hnsw.iterative_scan = strict_order`), marks retrieved vs. explicitly cited chunks, and persists turns as JSONB.
4. **Frontend SPA (`frontend/src`):** React `AuthProvider` restores stored Bearer tokens via `/api/v1/auth/me`, gates the workspace behind `AuthScreen`, attaches Bearer tokens automatically in `apiClient`, guards against stale `401` and rapid document/session switch races via `AbortController`, and renders truncation and citation status notices.

---

## 5. Project Folder Structure

```text
ai-document-reader-using-rag/
├── .env.example                 # Template environment variables (placeholders only)
├── .gitignore                   # Excludes .env*, uploads, .venv, node_modules, dist, caches
├── docker-compose.yml           # PostgreSQL 16 + pgvector (and optional Adminer profile)
├── README.md
├── backend/
│   ├── alembic.ini              # Alembic configuration
│   ├── alembic/                 # Migration environment & versioned schema scripts
│   ├── pytest.ini               # Pytest settings & integration marker registration
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py              # FastAPI app factory, CORS, lifespan DB check
│   │   ├── api/v1/              # auth, documents, resumes, chat, health routers
│   │   ├── core/                # config validation, security/JWT, rate limiting, error envelopes
│   │   ├── db/                  # SQLAlchemy Base, SessionLocal, startup/migration verification
│   │   ├── models/              # ORM models (User, Document, DocumentChunk, ResumeAnalysis, Chat*)
│   │   ├── schemas/             # Pydantic request/response contracts
│   │   └── services/            # ingestion, analyzer, rag_chat, llm_utils, mock_ai
│   └── tests/                   # Offline unit tests + live PostgreSQL/pgvector integration tests
└── frontend/
    ├── index.html
    ├── package.json
    ├── package-lock.json
    ├── tsconfig*.json
    ├── vite.config.ts           # Dev server proxy (/api -> http://127.0.0.1:8000)
    ├── src/
    │   ├── App.tsx
    │   ├── main.tsx
    │   ├── index.css
    │   ├── api/client.ts        # Bearer token storage, stale-safe 401 handler, 422/429 parsing
    │   ├── auth/                # AuthContext and login/register validation
    │   ├── components/          # AuthScreen, DocumentSidebar, ResumeDashboard, KpiGrid, RagChatPanel
    │   ├── types/api.ts         # TypeScript contracts aligned with backend schemas
    │   └── utils/               # AbortController / lifecycle helpers
    └── tests/                   # API client, auth flow, and workspace Stage C unit tests
```

---

## 6. Prerequisites

- **Python:** 3.10+
- **Node.js & npm:** Node.js 20+ (used for Vite dev/build and `node --test`)
- **Docker & Docker Compose:** For PostgreSQL 16 + `pgvector`
- **OpenAI API Key:** Required only when running with `MOCK_AI=false`

---

## 7. Local Setup Instructions

1. Create your local environment file from the template:
   ```bash
   cp .env.example .env
   ```
2. Edit `.env` with your local database credentials, a generated `JWT_SECRET_KEY`, and either `MOCK_AI=true` (for local development without API credits) or a valid `OPENAI_API_KEY` with `MOCK_AI=false`.

---

## 8. Environment Variable Configuration

See [.env.example](.env.example) for all supported variables:

| Variable | Example / Placeholder | Notes |
| --- | --- | --- |
| `POSTGRES_USER` | `postgres` | PostgreSQL container user |
| `POSTGRES_PASSWORD` | `postgres` | Change to a strong password outside local dev |
| `POSTGRES_DB` | `ai_resume_rag` | Target database name |
| `POSTGRES_HOST_PORT` | `5433` | Host port mapped to container `5432` |
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5433/ai_resume_rag` | Must match PostgreSQL settings |
| `OPENAI_API_KEY` | `your-openai-api-key-here` | Required when `MOCK_AI=false` |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat & resume evaluation model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model identifier |
| `EMBEDDING_DIMENSIONS` | `1536` | Must match `document_chunks.embedding` column (`1536`) |
| `MOCK_AI` | `false` | Allowed only when `APP_ENV` is `development`, `dev`, `local`, or `test` |
| `APP_ENV` | `development` | Set `production` for hardened deployment checks |
| `JWT_SECRET_KEY` | `dev-insecure-jwt-secret-change-in-production-32bytes` | Generate a high-entropy 32+ char secret for production |
| `JWT_EXPIRE_MINUTES` | `60` | Access token lifetime in minutes |
| `CORS_ORIGINS` | `["http://localhost:5173"]` | Explicit frontend origins (wildcards rejected in production) |
| `UPLOAD_DIR` | `./uploads` | Persistent directory for uploaded documents |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum allowed upload size in MB |
| `RATE_LIMIT_ENABLED` | `true` | Enables per-IP/per-user in-memory rate limiting |

---

## 9. Docker Compose & PostgreSQL + pgvector Setup

Start PostgreSQL 16 with `pgvector`:

```bash
docker compose up -d
```

PostgreSQL listens on `localhost:5433` (configurable via `POSTGRES_HOST_PORT`).

To optionally start the Adminer web viewer on port `8085`:

```bash
docker compose --profile tools up -d
```

---

## 10. Alembic Database Migrations

Create and activate the backend virtual environment first, then apply all database migrations before running the backend:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
```

To inspect generated SQL offline without modifying a live database:

```bash
alembic upgrade head --sql
```

In production (`APP_ENV=production`), startup verifies that Alembic schema migrations and `pgvector` are ready and never calls `Base.metadata.create_all()`.

---

## 11. Backend Startup

From `backend/` (with `.venv` activated and PostgreSQL running):

```bash
uvicorn app.main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/api/v1/health`
- OpenAPI docs (enabled in development by default, disabled in production): `http://localhost:8000/docs`

---

## 12. Frontend Startup

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests to `http://127.0.0.1:8000` (or set `VITE_API_BASE_URL` if serving separately).

---

## 13. User Registration & Login

All document, resume analysis, and chat routes require authentication:

- **UI:** Use the **Create Account** tab to register (requires a valid email and a password of at least 8 characters), or **Sign In** with an existing account.
- **API Endpoints:**
  - `POST /api/v1/auth/register` — Creates an active user account and returns a Bearer `TokenResponse`.
  - `POST /api/v1/auth/login` — Authenticates credentials and returns a Bearer `TokenResponse`.
  - `GET /api/v1/auth/me` — Validates the Bearer token and returns the authenticated user profile.

---

## 14. Development Mock Mode (`MOCK_AI=true`) & Limitations

Setting `MOCK_AI=true` in `.env` (permitted only in `development`, `dev`, `local`, or `test` environments) enables deterministic offline testing without consuming OpenAI credits:

- **Mock Embeddings (`mock-lexical-hash`):** Vectors are generated via deterministic `blake2b` token hashing. They test `pgvector` storage, HNSW indexing, and filtering **only**—they do **not** capture semantic similarity.
- **Mock RAG Answers (`MockChatResponderClient`):** Responses are simulated outputs clearly prefixed with `[MOCK_AI]` that quote up to 3 retrieved excerpts verbatim. They do **not** validate real answer synthesis or semantic retrieval quality.
- **Mock Resume Evaluation (`mock-ai-resume-evaluator`):** Rubric scores and overview sections use deterministic keyword/section heuristics and are tagged `is_mock: true` / `[MOCK_AI]`. Mock analyses are isolated in the database and are never returned as real AI results when `MOCK_AI=false`.

---

## 15. Real OpenAI Integration Requirements

To run with live OpenAI models:

1. Set `MOCK_AI=false` in `.env`.
2. Set `OPENAI_API_KEY` to a valid OpenAI API key with available quota.
3. Confirm `OPENAI_EMBEDDING_MODEL` produces vectors matching `EMBEDDING_DIMENSIONS` (default `1536` for `text-embedding-3-small`).
4. **Re-upload mock-indexed documents:** Documents uploaded while `MOCK_AI=true` are flagged `is_mock_embedded=true` and are blocked from querying in real AI mode to prevent mixing lexical-hash and OpenAI vector spaces.

> **Verification note:** Live OpenAI API calls (real embeddings, follow-up query rewriting, chat completions, and structured resume evaluations) have **not yet been tested** against OpenAI endpoints in this repository; all automated verification to date used deterministic mocks, stubs, and a live PostgreSQL + `pgvector` instance.

---

## 16. Running Backend & Frontend Tests

### Backend

```bash
cd backend

# Complete offline unit test suite (67 unit tests)
.venv/bin/pytest -v -m "not integration"

# Python bytecode compile check
.venv/bin/python -m compileall -q app tests

# Live PostgreSQL + pgvector integration tests (uses isolated `ai_resume_rag_test` DB)
.venv/bin/pytest -v tests/test_pgvector_integration.py
```

> Integration tests automatically skip when PostgreSQL is unreachable and refuse to run if `TEST_DATABASE_URL` points to the development database name.

### Frontend

```bash
cd frontend

# Strict TypeScript check & production bundle
./node_modules/.bin/tsc -p tsconfig.app.json --noEmit
npm run build

# Unit tests for API client, auth validation/session flow, and Stage C citation/truncation helpers
./node_modules/.bin/esbuild tests/apiClient.test.ts --bundle --platform=node --format=esm --outfile=/tmp/apiClient.test.mjs
./node_modules/.bin/esbuild tests/authFlow.test.ts --bundle --platform=node --format=esm --jsx=automatic "--banner:js=import { createRequire as _cr } from 'node:module'; const require = _cr(import.meta.url);" --outfile=/tmp/authFlow.test.mjs
./node_modules/.bin/esbuild tests/workspaceStageC.test.ts --bundle --platform=node --format=esm --jsx=automatic "--banner:js=import { createRequire as _cr } from 'node:module'; const require = _cr(import.meta.url);" --outfile=/tmp/workspaceStageC.test.mjs
node --test /tmp/apiClient.test.mjs /tmp/authFlow.test.mjs /tmp/workspaceStageC.test.mjs
rm -f /tmp/apiClient.test.mjs /tmp/authFlow.test.mjs /tmp/workspaceStageC.test.mjs
```

---

## 17. Security Notes

- **Token Storage Trade-Off:** The frontend persists Bearer JWT tokens in `localStorage` for reload persistence without cookie/CSRF changes. Because `localStorage` is script-accessible if an XSS vulnerability occurs, production deployments should pair the app with restrictive Content Security Policy (CSP) headers or migrate to `httpOnly`, `Secure`, `SameSite` cookies.
- **Prompt Injection Boundaries:** Resume and RAG prompts wrap extracted document content inside sanitized `<untrusted_document_content>` delimiters and instruct models to treat excerpts strictly as passive data.
- **Upload & File Safety:** Multipart uploads enforce byte limits while streaming before disk writes, validate extensions and magic signatures, sanitize filenames, enforce owner-scoped access checks, and store files with restrictive permissions (`0o700` / `0o600`).
- **Rate Limiting:** Built-in rate limiting uses in-memory per-worker sliding windows and only trusts `X-Forwarded-For` when `TRUST_PROXY_HEADERS=true`; multi-worker production deployments should enforce shared rate limits in a reverse proxy or Redis.
- **Production Config Guardrails:** When `APP_ENV` is outside local/dev/test, startup rejects `MOCK_AI=true`, placeholder OpenAI keys, default PostgreSQL credentials, weak/default JWT secrets, and wildcard CORS origins.

---

## 18. Known Limitations & Future Improvements

- **Score Disclaimer:** The 0–100 rubric score is a transparent heuristic quality indicator, **not** an official employer ATS score or hiring prediction.
- **Syntactic Citations Only (`citations_verified=false`):** The RAG pipeline distinguishes retrieved context chunks from chunks matching explicit `Chunk N` / `Excerpt N` markers in the answer; semantic claim-level entailment verification is not implemented.
- **No Built-In OCR:** Image-only/scanned PDFs without selectable text are flagged `needs_ocr` rather than processed with OCR.
- **Live OpenAI Testing Pending:** End-to-end validation with real OpenAI API credits remains to be run.
- **Browser UI E2E & Visual Polish:** Frontend tests currently run via Node (`node --test`) and `react-dom/server` (`renderToStaticMarkup`); headless browser testing (e.g., Playwright) and a dedicated responsive SaaS UI redesign are natural next steps.
