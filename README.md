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

### Implemented (Phase 1, Phase 2 & Phase 3)
- FastAPI application initialized in `app/main.py` (`InterviewForge AI`, version `1.0.0`) with lifespan-managed resources.
- Python `3.13.13` virtual environment (`.venv`) configured with `FastAPI 0.165.2`, `Uvicorn 0.55.0`, `Pydantic 2.14.4`, `Psycopg 3.3.9` (`psycopg[binary,pool]`), `pgvector 0.5.1`, `pydantic-settings 2.16.4`, `python-dotenv 1.2.4`, and `pytest 9.2.0`.
- Cross-platform server entry point (`run.py`) ensuring a Psycopg-compatible `SelectorEventLoop` on Windows in both normal and reload modes.
- Secure environment configuration in `app/config.py` using Pydantic `SecretStr` and PostgreSQL URL validation.
- Asynchronous Supabase PostgreSQL connection pool (`AsyncConnectionPool`) in `app/database/connection.py` sized for free-tier limits (`min_size=1`, `max_size=3`, `timeout=10.0s`).
- Service & database verification endpoints (`GET /`, `GET /health`, `GET /health/db`), OpenAPI schema (`/openapi.json`), and Swagger UI (`/docs`).
- **Phase 3 Dataset Pipeline (`app/schemas/`, `app/ai/rag/`, `data/`, `evaluation/`, `scripts/`, `tests/`):**
  - Strict Pydantic schemas (`QuestionRecord`, `RubricRecord`, `JobDescriptionRecord`, `EvaluationTestRecord`, `LearningResourceRecord`) and centralized taxonomy (`taxonomy.py`).
  - Read-only `DataLoader` (JSON + Markdown Q&A adapters), deterministic `DataPreprocessor` (Unicode NFKC, deduplication, quarantine), `run_quality_audit`, and `DataValidator`.
  - `440` normalized open-source questions and a curated `290`-record bundle (`100` questions [40 easy / 40 medium / 20 hard], `100` rubrics, `10` JDs, `50` evaluation tests, `30` free learning resources).
  - Repeatable CLI scripts (`scripts/prepare_dataset.py`, `scripts/validate_dataset.py`) and `pytest` regression suite (`tests/test_dataset.py`).

### Planned (Phases 4–19)
- RAG embedding generation (`pgvector` 768-dim) and retrieval pipeline.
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
4. RAG pipeline implementation
5. LLM integration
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
