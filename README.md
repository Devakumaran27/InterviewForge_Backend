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

## Phase 6.1 – Core AI Architecture & Multimodal Design

- **Active Branch:** `feature/core-ai-modules` (branched from `main` at `f4ec435`).
- **Architecture & Contracts:** `docs/core_ai_architecture.md`, `docs/core_ai_module_contracts.md`, `docs/project_roadmap.md`.
- **LangChain Plan:** Minimum dependency `langchain-core` wrapping existing `LLMService` / `RAGGenerationService` / `RetrievalService` (`RunnableLambda`, `RunnableSequence`, `@tool`) without duplicating Gemini clients.
- **Multimodal Modes (Phase 13A):** Designed for Text-to-Text, Voice-to-Text, and Voice-to-Voice via a unified finalized transcript contract (parallel mic capture, VAD + manual fallback, local concept tracking, final evaluation only after completion).

## Phase 6.2 – LangChain Integration & Job Description Analyzer

- **Implemented:** `langchain-core==1.9.4` `RunnableLambda` / `RunnableSequence` adapter over `LLMService` (`app/ai/core/langchain_adapter.py`), `UnifiedCandidateAnswer` contracts (`app/schemas/core_ai.py`), versioned `core_ai.jd_analysis` (`1.0.0`) prompt (`app/ai/prompts/templates/core_ai.py`), and hardened `JobDescriptionAnalyzer` (`app/ai/core/jd_analyzer.py`).
- **Verification & Docs:** `docs/core_ai_jd_analysis.md`, `scripts/test_core_ai.py`, `tests/test_core_ai_jd_analyzer.py`, `data/reports/core_ai_phase_6_2_report.json`.

## Phase 6 Batch A – Competency Extractor & RAG Question Generator

- **Phase 6.3 (`CompetencyExtractor`):** `app/ai/core/competency_extractor.py` normalizes skills, maps domains, enforces required > preferred weights (normalized to `1.0`), assigns seniority-based difficulty, and reports unsupported skills and coverage warnings.
- **Phase 6.4 (`InterviewQuestionGenerator`):** `app/ai/core/question_generator.py` retrieves `internal_assessment` questions via `RetrievalService`, enforces rubric linkage and duplicate prevention, supports difficulty fallback and `core_ai.question_generation` (`v1.0.0`) LLM formulation, and projects candidate-safe `CandidateQuestion`.
- **Verification & Report:** `tests/test_core_ai_competency_extractor.py`, `tests/test_core_ai_question_generator.py`, `tests/test_core_ai_batch_a_integration.py`, `data/reports/core_ai_batch_a_report.json`.

## Phase 6 Batch B – Answer Analyzer, Rubric Evaluator, Knowledge-Gap Analyzer & Adaptive Difficulty Engine

- **Phase 6.5 (`CandidateAnswerAnalyzer`):** `app/ai/core/answer_analyzer.py` evaluates finalized `UnifiedCandidateAnswer` inputs (`text_to_text`, `voice_to_text`, `voice_to_voice`) via `core_ai.answer_analysis` (`v1.0.0`), `PromptRegistry`, `LLMService`, `InputSecurityValidator`, and `OutputSecurityValidator` with strict concept and verbatim evidence-quote grounding.
- **Phase 6.6 (`RubricEvaluator`):** `app/ai/core/rubric_evaluator.py` deterministically scores validated concept assessments against linked `RubricRecord` criteria, enforces bounds and partial-credit rules, and classifies `strong` (`>= 80`), `moderate` (`50 <= score < 80`), and `weak` (`< 50`) bands.
- **Phase 6.7 (`KnowledgeGapAnalyzer`):** `app/ai/core/knowledge_gap_analyzer.py` deterministically identifies and prioritizes `missing_knowledge`, `partial_understanding`, and `misconception` gaps without extra LLM calls.
- **Phase 6.8 (`AdaptiveDifficultyEngine` & `BatchBEvaluationPipeline`):** `app/ai/core/adaptive_difficulty.py` and `app/ai/core/evaluation_pipeline.py` enforce `easy -> medium -> hard` boundaries, competency coverage switching, and the minimum 8 scored rounds gate.
- **Verification & Demo:** `tests/test_core_ai_answer_analyzer.py`, `tests/test_core_ai_rubric_evaluator.py`, `tests/test_core_ai_knowledge_gap_analyzer.py`, `tests/test_core_ai_adaptive_difficulty.py`, `tests/test_core_ai_batch_b_integration.py`, `scripts/demo_core_ai_batch_b.py`, `data/reports/core_ai_batch_b_report.json`.

## Phase 6 Batch C – Follow-Up Generator, Off-Topic Detector & Decision Explanations

- **Phase 6.9 (`FollowUpQuestionGenerator`):** `app/ai/core/follow_up_generator.py` routes `AdaptiveDifficultyDecision` through `InterviewQuestionGenerator` with duplicate exclusion, rubric linkage, and exhaustion handling.
- **Phase 6.10 (`OffTopicDetector`):** `app/ai/core/off_topic_detector.py` deterministically redirects `off_topic` / `empty_or_invalid` responses without consuming scored rounds while allowing `explicit_unknown` ("I don't know") to be scored fairly.
- **Phase 6.11 (`DecisionExplanationGenerator`):** `app/ai/core/decision_explanation.py` produces candidate-safe adaptive decision explanations without exposing reference answers or rubrics.
- **Phase 6.12 (`BatchBEvaluationPipeline.process_turn`):** `app/ai/core/evaluation_pipeline.py` integrates the complete turn flow (`InterviewTurnResult` and `CandidateSafeTurnProjection`).
- **Verification & Report:** `tests/test_core_ai_batch_c_integration.py`, `data/reports/core_ai_phase_6_final_report.json`.

## Phase 7 – FastMCP Server & Assessment Tools

- **Server & Tools (`app/mcp/`):** `InterviewForge AI MCP Server` (`fastmcp==4.2.8`, local `stdio` transport) exposing `search_questions`, `get_rubric`, `calculate_score`, `check_duplicate_question`, `analyze_skill_gap`, and `recommend_resources` (`app/schemas/mcp_tools.py`).
- **Entry Point & Docs:** `scripts/run_mcp_server.py`, `docs/mcp_integration.md`.
- **Verification & Report:** `tests/test_mcp_integration.py` (4 protocol-level FastMCP client tests), `data/reports/mcp_phase_7_report.json`.

## Phase 8 – LangGraph Adaptive Interview Workflow

- **Workflow & Gateway (`app/ai/agents/` & `app/services/interview_workflow_service.py`):** Compiled `langgraph==1.3.2` `StateGraph` with `InterviewState`, `MCPClientGateway` (invoking all 6 FastMCP tools), `interrupt()`/`Command(resume=...)` pause-and-resume, off-topic redirection, adaptive routing, minimum 8 scored rounds, and `FinalInterviewAssessment` generation.
- **Demo & Docs:** `scripts/demo_interview_workflow.py`, `docs/langgraph_workflow.md`.
- **Verification & Report:** `tests/test_langgraph_workflow.py` (3 end-to-end LangGraph workflow tests), `data/reports/langgraph_phase_8_report.json`.

## Phase 9 – Persistent Interview Memory

- **Checkpointer & Repositories:** `PostgresCheckpointManager` (`langgraph-checkpoint-postgres==3.3.0`, `AsyncPostgresSaver`), `PostgresInterviewRepository`, `PostgresTurnRepository`, `PostgresAssessmentRepository`, `PostgresSubmissionRepository`, and `InterviewRecoveryService`.
- **Migrations & Security:** `migrations/004_interview_sessions.sql`, `migrations/005_interview_persistence.sql`, `migrations/006_interview_security.sql`, `migrations/007_interview_turn_input_modes.sql` (private `interviewforge` schema, partial unique scored-round index, RLS deny policies).
- **Verification & Docs:** `scripts/verify_interview_schema.py`, `scripts/demo_persistent_interview.py`, `tests/test_persistent_memory.py`, `docs/persistent_memory.md`.

## Phase 10 – Interview REST APIs & Session Authorization

- **API Layer (`app/api/` & `app/schemas/interview_api.py`):** Thin FastAPI `APIRouter` exposing `POST /interviews`, `POST /interviews/{interview_id}/start`, `POST /interviews/{interview_id}/answer`, `GET /interviews/{interview_id}`, and `GET /interviews/{interview_id}/report` with sanitized `APIErrorResponse` mapping and FastAPI lifespan wiring (`app/main.py`).
- **Authorization (`app/services/interview_access_service.py`):** Separates hiring-manager `X-API-Key` creation from interview-bound HMAC-SHA256 `Bearer` session tokens.
- **Verification & Docs:** `tests/test_interview_api.py` (3 FastAPI `TestClient` tests), `docs/interview_api.md`, `data/reports/interview_api_phase_10_report.json`.

## Phase 11 – PDF Assessment Report Generation

- **PDF Service & Endpoint (`app/services/pdf_report_service.py` & `app/api/routes/interviews.py`):** In-memory A4 ReportLab Platypus generator (`reportlab==5.1.3`) exposed via `GET /interviews/{interview_id}/report/pdf` with bounded worker-thread rendering, XML markup escaping, safe `http`/`https` link filtering, `Cache-Control: no-store`, and `InterviewForge_Assessment_<interview_id>.pdf` attachment headers.
- **Verification & Docs:** `tests/test_pdf_report.py` (3 `pypdf`-verified tests), `scripts/demo_pdf_report.py`, `docs/pdf_report.md`, `data/reports/pdf_report_phase_11_report.json`.

## Phase 12 – Backend Integration Testing

- **End-to-End Verification (`tests/test_backend_integration.py` & `scripts/demo_backend_integration.py`):** Verifies all 9 FastAPI endpoints, 8+ scored adaptive rounds, off-topic redirection, all 6 FastMCP protocol tools, all 3 finalized input modes, restart recovery, concurrency/idempotency, and dependency failure mapping (`500`/`503`/`504`). Passed `3/3` in both offline mode and live PostgreSQL integration mode (`INTERVIEWFORGE_RUN_BACKEND_PG_INTEGRATION=1`, mocked Gemini).
- **Mandatory Acceptance Gate (Phase 13B):** Frontend initialization remains gated until Phase 13 (n8n), Phase 13A (speech), and personal end-to-end backend acceptance testing by the project owner are complete.

## Phase 13 – n8n Cloud Automation & Restricted HTTPS Gateway

- **Cloud Workflows (`n8n/workflows/`):** `interview_setup.json` (`InterviewForge AI — Hiring Manager Interview Setup` with Form Trigger, input validation, Header Auth `X-API-Key`, `onError: "continueErrorOutput"`, `idempotency_key`, bounded retries max 2, Form Endings, configurable HTTPS Quick Tunnel placeholder) and `error_handler.json` (`InterviewForge AI — Automation Error Handler`).
- **Restricted Ingress Gateway (`app/api/tunnel_gateway.py`):** Exposes only `POST /interviews` with payload size and rate limits, denying `/docs`, `/openapi.json`, `/health/db`, and downstream interview routes (`403`). Cloudflare Quick Tunnel is temporary for Phase 13 demonstration and will be replaced or reconsidered during Phase 19 deployment.
- **Verification & Docs:** `tests/test_n8n_integration.py` (`3/3` passed; `369/369` total regression tests passed), live n8n Cloud manual verification (`IF-CLOUD-TEST-001` -> `int_530369a2b52ff6d2`, `IF-CLOUD-INVALID-001`, `IF-CLOUD-FAILURE-002` bounded `502` exhaustion + manual recovery -> `int_bd9dd2b05c415c76`), `docs/n8n_automation.md`, `data/reports/n8n_phase_13_report.json`.
- **Docs & Report:** `docs/backend_integration_testing.md`, `data/reports/backend_integration_phase_12_report.json`.

## Phase 13A – Multimodal Voice Streaming (Gemini Live STT & TTS)

- **WebSocket & Auth (`app/api/routes/voice.py`, `app/services/voice_session_service.py`):** Authenticated `/interviews/{interview_id}/voice` supporting `text_to_text`, `voice_to_text`, and `voice_to_voice` with `Authorization: Bearer` or bounded first-frame `auth`, query-token rejection, CORS origin checks, explicit cloud-processing disclosure (`ServerSessionReadyEvent`), and mandatory `consent_accepted=True` before recording.
- **Streaming & Finalization (`app/ai/speech/`):** Concurrent 16 kHz mono PCM16 capture (`BoundedAudioBuffer`, `ParallelAudioPipeline`), real-time `partial_transcript` publication (`TranscriptPublisher`), local observational `PreliminaryConceptTracker`, `TranscriptFinalizationController` (`0.25s` settle window after `manual_complete`), and explicit `confirm_transcript` fallback (`needs_confirmation`).
- **Voice-to-LangGraph & TTS (`app/services/voice_interview_bridge.py`, `app/services/voice_synthesis_service.py`):** `VoiceInterviewBridge` converts finalized/confirmed transcripts to `UnifiedCandidateAnswer(is_finalized=True)` and delegates to `InterviewWorkflowService.submit_answer(...)` (sharing advisory locks, payload-conflict detection, and idempotent recovery). `GeminiTTSProvider` (`gemini-3.8-flash-lite-tts`, `Kore`, `v1beta`) synthesizes approved interviewer text into validated 24 kHz mono 16-bit WAV with byte/TTL-bounded LRU caching and safe `voice_to_text` fallback.
- **Persistent Free-Tier Quota & Privacy (`app/ai/speech/voice_quota.py`, `app/ai/speech/quota_ledger.py`):** Fail-closed `VoiceExecutionGuard` + exclusive-locked `VoiceQuotaLedger` (`data/llm/voice_usage`), `VOICE_LIVE_ENABLED=false` default, `HttpRetryOptions(attempts=1)`, single-worker Uvicorn enforcement (`WEB_CONCURRENCY <= 1`), and full in-memory buffer/transcript/token cleanup on disconnect or completion.
- **Verification & Limitations (`docs/voice_architecture.md`, `docs/voice_integration_contracts.md`, `scripts/verify_live_multimodal_interview.py`):** `405/405` offline regression (`36/36` targeted voice tests); bounded live Stage A (`gemini-transcribe-live-1` connectivity + partial recognition), Stage B Config 1 (live STT + offline LangGraph + live TTS + local playback), and Stage C (live Supabase PostgreSQL persistence, concurrency, restart recovery, and cleanup). Provider-confirmed STT `FINAL_TRANSCRIPT` remains unverified (handled by explicit confirmation fallback); full live LLM + voice + Supabase integration and `Phase 13B` manual backend acceptance remain pending before frontend development.

## Coding Standards

Every repository-owned Python function and method must contain no more than 60 physical source lines (target 30–60). Run `scripts/check_function_length.py` before completing every development phase.
