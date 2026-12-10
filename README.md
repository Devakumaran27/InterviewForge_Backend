# InterviewForge AI — Backend

**RAG-Enhanced Agentic Adaptive Interview Simulator with MCP-Powered Assessment and Persistent Cloud Memory.**

---

## Project Overview

InterviewForge AI is an intelligent, adaptive technical interview simulator backend designed to conduct personalized technical interviews tailored to job descriptions, target seniority levels, and real-time candidate performance.

This repository (`InterviewForge_Backend`) houses the FastAPI backend service, which will orchestrate LangGraph-based adaptive interview workflows, LangChain/RAG question retrieval, FastMCP assessment tools, Supabase PostgreSQL + `pgvector` persistent memory, ReportLab PDF report generation, and n8n automation integration.

---

## Problem Statement

Traditional technical interviews and static question banks suffer from several limitations:
- **Lack of personalization:** Generic question sets fail to align closely with specific job descriptions and role seniority.
- **Static difficulty:** Fixed interviews cannot dynamically adapt up or down based on a candidate's live responses.
- **Inconsistent evaluation:** Manual scoring without structured rubrics introduces subjectivity and makes competency-level gap analysis difficult.
- **Limited context continuity:** Stateless screening tools cannot maintain persistent interview memory, detect off-topic answers, or explain follow-up decisions transparently.

---

## Proposed Solution

InterviewForge AI addresses these challenges with a modular, backend-first agentic architecture:
1. **Job Description & Competency Extraction:** Parses job descriptions to extract structured technical competencies and target seniority expectations.
2. **RAG-Powered Question Retrieval:** Uses 768-dimensional Gemini embeddings stored in Supabase PostgreSQL with `pgvector` for semantic similarity search across curated technical question banks.
3. **Agentic Adaptive Workflow (LangGraph):** Executes a stateful, minimum eight-round scored interview loop with conditional routing, dynamic difficulty adjustment, off-topic detection/redirection, and visible explanations for follow-up decisions.
4. **MCP-Powered Assessment (FastMCP):** Exposes structured evaluation and scoring tools via Model Context Protocol (MCP) for rubric-based grading.
5. **Persistent Cloud Memory & Reporting:** Persists LangGraph state via PostgreSQL Checkpointer in Supabase and generates downloadable competency-wise PDF assessment reports using ReportLab.

---

## Current Implementation Status

### Implemented (Phase 1, Phase 2, Phase 3 & Phase 4.1–4.7)
- FastAPI application initialized in `app/main.py` (`InterviewForge AI`, version `1.0.0`) with lifespan-managed resources.
- Python `3.13.13` virtual environment (`.venv`) configured with `FastAPI 0.165.2`, `Uvicorn 0.55.0`, `Pydantic 2.14.4`, `Psycopg 3.3.9`, `pgvector 0.5.1`, `pydantic-settings 2.16.4`, `python-dotenv 1.2.4`, `pytest 9.2.0`, and `google-genai 3.7.0`.
- Cross-platform server entry point (`run.py`) ensuring a Psycopg-compatible `SelectorEventLoop` on Windows in both normal and reload modes.
- Secure environment configuration in `app/config.py` using Pydantic `SecretStr` and PostgreSQL URL validation.
- Asynchronous Supabase PostgreSQL connection pool (`AsyncConnectionPool`) in `app/database/connection.py` sized for free-tier limits (`min_size=1`, `max_size=3`, `timeout=10.0s`).
- Service & database verification endpoints (`GET /`, `GET /health`, `GET /health/db`), OpenAPI schema (`/openapi.json`), and Swagger UI (`/docs`).
- **Phase 3 Dataset Pipeline (`app/schemas/`, `app/ai/rag/`, `data/`, `evaluation/`, `scripts/`, `tests/`):**
  - Strict Pydantic schemas (`QuestionRecord`, `RubricRecord`, `JobDescriptionRecord`, `EvaluationTestRecord`, `LearningResourceRecord`) and centralized taxonomy (`taxonomy.py`).
  - Read-only `DataLoader`, deterministic `DataPreprocessor`, `run_quality_audit`, and `DataValidator`.
  - `440` normalized open-source questions and a curated `290`-record bundle (`100` questions, `100` rubrics, `10` JDs, `50` evaluation tests, `30` free learning resources).
- **Phase 4.1–4.2 RAG Document Generation & Structure-Aware Chunking:**
  - `DocumentRecord` (`app/schemas/document.py`) and `DocumentGenerator` (`app/ai/rag/document_generator.py`) generating `100` `internal_assessment_only` question documents and `30` `candidate_safe` learning resource documents (`130` total).
  - `ChunkRecord` (`app/schemas/chunk.py`), offline `TokenCounter` (`app/ai/rag/token_counter.py`), and `DocumentChunker` (`app/ai/rag/chunking.py`) implementing record-aware atomic chunking (`130` atomic chunks, `0` split, `0` oversized) with separate retrieval-focused `embedding_text` (excluding reference answers and raw URLs).
  - CLI scripts (`scripts/generate_documents.py`, `scripts/generate_chunks.py`) and `pytest` suites.
- **Phase 4.3 Embedding Integration (`app/schemas/embedding.py`, `app/ai/rag/embeddings/`):**
  - Selected `gemini-embedding-001` (`768` dimensions, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) via `google-genai 3.7.0` with manual L2 normalization and optional `GEMINI_API_KEY` (`SecretStr`).
  - Enforces embedding strictly on `chunk.embedding_text` (excluding reference answers, rubrics, and PII), typed retryable/permanent error handling, and offline mocked smoke test (`scripts/test_embedding_service.py`).
- **Phase 4.4 Batch Embedding Processor (`app/schemas/batch.py`, `app/ai/rag/embeddings/batch_processor.py`):**
  - Native multi-input `embed_documents(texts)` via `client.aio.models.embed_content`, `asyncio.Semaphore` bounded concurrency (`EMBEDDING_MAX_CONCURRENCY=2`), `EMBEDDING_BATCH_SIZE=16`, exponential backoff with jitter (`Retry-After` aware), and safe abort on daily quota/auth errors.
  - Offline mocked batch smoke test (`scripts/test_batch_processor.py`) and `pytest` suite (`tests/test_batch_processor.py`).
- **Phase 4.5 Quota Management, Persistent Checkpointing & Crash Recovery (`app/schemas/quota.py`, `app/schemas/checkpoint.py`, `app/ai/rag/embeddings/`):**
  - Asynchronous `QuotaManager` enforcing conservative sliding-window RPM/TPM and persistent Pacific-timezone RPD budgets (`EMBEDDING_RPM_LIMIT=10`, `EMBEDDING_TPM_LIMIT=10000`, `EMBEDDING_RPD_LIMIT=100`, `20%` safety margin).
  - Atomic `CheckpointManager` with single-writer lock, corrupted-checkpoint backup recovery, model-aware local embedding cache, failed-record quarantine, and offline recovery smoke test (`scripts/test_quota_checkpoint.py`).
- **Phase 4.6 Supabase PostgreSQL & `pgvector` Schema (`migrations/`, `app/database/`):**
  - Deployed version-controlled SQL migrations (`001_interview_catalog.sql`, `002_rag_storage.sql`, `003_indexes_and_security.sql`) to Supabase PostgreSQL `17.12` under private schema `interviewforge` (`9` tables, `18` RLS deny policies for `anon`/`authenticated`, `extensions.vector(768)`).
  - Dry-run-by-default migration runner (`scripts/apply_migrations.py`), `VectorStore`, parameterized catalog/RAG repositories (`app/database/repositories.py`), and `DatabaseSchemaValidator` (`scripts/verify_database_schema.py`).
  - *Runtime Role Note:* The current pool connection uses `postgres` (`BYPASSRLS`); a separate least-privilege runtime role (`interviewforge_app`) without `SUPERUSER`/`BYPASSRLS`/`CREATEROLE` is recommended for production hardening.
- **Phase 4.7 Curated & RAG Vector Ingestion Pipeline (`app/schemas/ingestion.py`, `app/ai/rag/rag_ingestion.py`, `app/services/ingestion_service.py`):**
  - Deterministic dataset fingerprinting across all 8 curated/document/chunk files, schemas, and embedding config.
  - Transaction-safe `RAGIngestionPipeline` & `IngestionService` (completes external embeddings & checkpoints before opening the DB transaction), dry-run/offline/live/verify CLI (`scripts/ingest_dataset.py`), and read-only DB integrity verifier (`scripts/verify_ingestion.py`).

### Planned (Phases 4.8–19)
- Batch embedding generation (`pgvector` 768-dim) and Supabase RAG retrieval pipeline.
- LLM integration (Claude / Gemini with CFRSI approval) and Gemini Embeddings.
- Core AI modules (JD analyzer, rubric evaluator, difficulty adapter, off-topic detector).
- Custom FastMCP server and assessment tools.
- LangGraph adaptive interview workflow (minimum 8 scored rounds) with PostgreSQL Checkpointer.
- Full interview REST APIs and ReportLab PDF assessment report generation.
- Pytest test suite and n8n Form Trigger automation integration.
- Separate `InterviewForge_Frontend` Streamlit application.

---

## Planned Core Features

- Job description analysis and competency extraction
- Adaptive technical question generation
- Minimum eight scored interview rounds
- Semantic question retrieval using RAG (`pgvector`)
- Rubric-based answer evaluation
- Dynamic difficulty adjustment
- Context-aware follow-up questions with visible decision explanations
- Off-topic answer detection and redirection
- Persistent interview memory (Supabase PostgreSQL Checkpointer)
- MCP-powered assessment tools (`FastMCP`)
- Competency-wise performance analysis and personalized learning recommendations
- Downloadable PDF assessment reports (`ReportLab`)
- Automated interview initialization using self-hosted `n8n` Form Trigger

---

## Technology Stack

| Layer | Planned / Current Technologies |
| :--- | :--- |
| **Backend** | Python 3.13.13, FastAPI, Pydantic, Psycopg 3, Asyncio, Uvicorn |
| **Generative AI** | Claude API / Gemini, Gemini Embeddings (768-dim), LangChain, RAG |
| **Agentic AI** | LangGraph (conditional routing, PostgreSQL Checkpointer, HITL), FastMCP |
| **Database** | Supabase PostgreSQL, `pgvector` |
| **Automation** | Self-hosted n8n |
| **Reporting & Testing** | ReportLab, Pytest, Swagger UI, Python logging |
| **Frontend (Separate Repo)** | Streamlit (REST API integration) |

---

## Folder Structure

```text
backend/
├── app/
│   ├── database/
│   │   ├── __init__.py
│   │   └── connection.py
│   ├── __init__.py
│   ├── config.py
│   └── main.py
├── .venv/               # Local virtual environment (gitignored)
├── .env                 # Environment variables (gitignored)
├── .env.example         # Safe placeholder configuration
├── .gitignore
├── README.md
├── requirements.txt
└── run.py               # Cross-platform server entry point
```

---

## Prerequisites

- **Python:** `3.13.13` (verified compatible with installed dependencies)
- **Git**
- **PowerShell / Terminal**

---

## Python 3.13 Virtual Environment Setup

Create and activate the virtual environment in the `backend/` root directory (Windows PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Verify the active Python version:

```powershell
python --version
# Expected: Python 3.13.13
```

---

## Dependency Installation

Upgrade `pip` and install the pinned dependencies from `requirements.txt`:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
```

Currently pinned dependencies (`requirements.txt`):
- `fastapi==0.165.2`
- `uvicorn==0.55.0`
- `psycopg[binary,pool]==3.3.9`
- `pgvector==0.5.1`
- `pydantic-settings==2.16.4`
- `python-dotenv==1.2.4`

---

## Supabase PostgreSQL & Environment Configuration

### Architecture & Session Pooler Setup
- **Primary Database:** Supabase PostgreSQL (free-tier, Singapore region) with `pgvector` (`0.8.2`) enabled.
- **Connection Mode:** Supabase **Session Pooler** (port `5432`) for IPv4-compatible, persistent pooled connections via Psycopg 3 `AsyncConnectionPool`.
- **Pool Sizing (Free-Tier Friendly):**
  - `db_pool_min_size`: `1`
  - `db_pool_max_size`: `3`
  - `db_connect_timeout`: `10.0` seconds

### Environment Variables
Copy `.env.example` to `.env` and fill in your actual Supabase Session Pooler connection string (never commit `.env`):

```env
DATABASE_URL=postgresql://postgres.<project-ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres
```

`app/config.py` loads `DATABASE_URL` as a Pydantic `SecretStr` and validates the `postgresql://` or `postgres://` scheme without logging credentials.

---

## Server Startup Commands

### Normal Startup (Recommended — Cross-Platform)
```powershell
python run.py
```

### Development Startup (Auto-Reload)
```powershell
python run.py --reload
```
*(Or directly with Uvicorn: `python -m uvicorn app.main:app --reload`)*

### Windows Event Loop Compatibility Note
On Windows, Psycopg 3 async mode (`AsyncConnectionPool`) requires `SelectorEventLoop` and cannot run on `ProactorEventLoop`. Uvicorn `0.55.0` defaults to `ProactorEventLoop` when started without `--reload` on Windows. `run.py` resolves this cleanly before the event loop is created by setting `WindowsSelectorEventLoopPolicy` with `loop="none"` on Windows in non-reload mode, while preserving `loop="auto"` on Linux/macOS.

Interactive API documentation is available at:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

---

## Available API Endpoints

| Method | Path | Description | Status Code |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Verify that the backend application is running | `200 OK` |
| `GET` | `/health` | Verify service availability | `200 OK` |
| `GET` | `/health/db` | Verify PostgreSQL (`SELECT 1`) and `pgvector` availability | `200 OK` / `503` |
| `GET` | `/docs` | Swagger UI interactive documentation | `200 OK` |
| `GET` | `/openapi.json` | OpenAPI 3 specification | `200 OK` |

---

## Sample JSON Responses

### `GET /`

```json
{
  "project": "InterviewForge AI",
  "version": "1.0.0",
  "status": "running"
}
```

### `GET /health`

```json
{
  "status": "healthy",
  "service": "InterviewForge Backend"
}
```

### `GET /health/db`

Healthy (`200 OK`):

```json
{
  "status": "healthy",
  "database": "connected",
  "pgvector": "available",
  "pgvector_version": "0.8.2"
}
```

Database Unavailable (`503 Service Unavailable`):

```json
{
  "status": "unhealthy",
  "database": "unavailable"
}
```

---

## Database Testing Instructions

1. **Verify dependencies:**
   ```powershell
   pip check
   ```
2. **Start the server and check database health:**
   ```powershell
   python run.py
   # In another terminal:
   Invoke-WebRequest -Uri http://127.0.0.1:8000/health/db -UseBasicParsing
   ```
3. **Verify `pgvector` cosine distance directly via the pool:**
   Run a quick check executing `SELECT 1;`, `SELECT extversion FROM pg_extension WHERE extname = %s;` (`vector`), and `SELECT '[1,2,3]'::vector <=> '[1,2,3]'::vector;` (expected `0.0`).

---

## Phase-Wise Development Roadmap

1. **FastAPI backend initialization** *(Completed)*
2. **Supabase PostgreSQL and `pgvector` integration** *(Completed)*
3. **Dataset preparation** *(Completed)*
4. **RAG pipeline implementation** *(Phase 4.1–4.10 Completed & Audited; Live Supabase Knowledge Base Populated; See [docs/rag_architecture.md](docs/rag_architecture.md) and [data/README.md](data/README.md))*
5. **LLM integration** *(Phase 5.1–5.7 Complete (`feature/llm-integration`): Provider Abstraction, Gemini Live Smoke-Verified, Structured Output, Prompt Registry, Quota/Retry Reliability & Offline RAG-Grounded Generation; See [docs/llm_architecture.md](docs/llm_architecture.md), [docs/rag_generation_architecture.md](docs/rag_generation_architecture.md), and [docs/rag_generation_security.md](docs/rag_generation_security.md))*
6. Core AI modules
7. Custom MCP server and tools
8. LangGraph adaptive interview workflow
9. Persistent agent memory
10. Interview REST APIs
11. Assessment and PDF report generation
12. Backend testing and evaluation
13. n8n automation integration
14. Frontend initialization (`InterviewForge_Frontend`)
15. Frontend API integration
16. Live interview interface
17. Performance dashboard
18. End-to-end testing
19. Deployment and documentation


## Phase 5.8 – Prompt Injection Defenses & Security Testing

- Security modules: `app/ai/security/` and `app/schemas/llm_security.py`.
- Documentation: `docs/llm_security_threat_model.md`, `docs/llm_security_architecture.md`, `docs/llm_security_testing.md`, `docs/llm_security_limitations.md`.
- Offline benchmark: `.\.venv\Scripts\python.exe scripts/test_llm_security.py` (`evaluation/llm_security_benchmark.json` -> `data/reports/llm_security_offline_report.json`).

## Phase 5.9 – LLM Evaluation & Live Preflight (Stage A)

- Evaluation modules: `app/ai/evaluation/`, `app/schemas/llm_evaluation.py`, `app/services/llm_evaluation_service.py`.
- Offline evaluation CLI: `.\.venv\Scripts\python.exe scripts/test_llm_evaluation.py --offline`.
- Live RAG preflight: `.\.venv\Scripts\python.exe scripts/verify_rag_generation_live.py --preflight`.
- Documentation: `docs/phase_5_8_security_evidence_audit.md`, `docs/llm_evaluation_architecture.md`, `docs/llm_evaluation_methodology.md`, `docs/llm_evaluation_results.md`, `docs/rag_live_evaluation_plan.md`, `docs/database_connectivity_troubleshooting.md`.

## Phase 5.10 – Technical Closure & Deferred Live Verification

- **Status:** `phase_5_10_verified_with_deferred_live_checks_awaiting_git_approval` (`production_readiness: false`).
- **Implemented:** Provider abstraction, async `GeminiLLMProvider` (`gemini-3.5-flash-lite`), `StructuredOutputParser`, versioned `PromptRegistry`, `TokenBudgetManager` / `GenerationQuotaManager` / `RetryManager` / `PersistedCombinedRequestBudget` / `PersistedConsumedAuthorizationRegistry`, `RAGGenerationService`, `app/ai/security/`, `app/ai/evaluation/`, and `read_only_transaction` (`transaction_read_only=on`).
- **Deferred Live Verification:** Live RAG generation (`rag-live-d1a2dcd91e`) stopped on Gemini HTTP `503`; live structured output, grounding, citation quality, and assessment scoring remain `not_evaluated`.
- **Closure & Handoff Docs:** `docs/phase_5_completion_report.md`, `docs/phase_5_deferred_live_verification.md`, `docs/phase_5_llm_architecture.md`, `docs/phase_6_handoff.md`.
