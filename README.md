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

### Implemented (Phase 1)
- FastAPI application initialized in `app/main.py` (`InterviewForge AI`, version `1.0.0`).
- Python `3.13.13` virtual environment (`.venv`) configured with `FastAPI 0.165.2`, `Uvicorn 0.55.0`, and `Pydantic 2.14.4`.
- Basic service verification endpoints:
  - `GET /` — application metadata and running status.
  - `GET /health` — service health check.
- Automatic OpenAPI schema (`/openapi.json`) and Swagger UI (`/docs`).
- Project `.gitignore` configured to exclude `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, and `*.log`.

### Planned (Phases 2–19)
- Supabase PostgreSQL and `pgvector` integration (768-dimensional embeddings).
- Technical question dataset preparation and RAG retrieval pipeline.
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
│   ├── __init__.py
│   └── main.py
├── .venv/               # Local virtual environment (gitignored)
├── .env                 # Environment variables (gitignored)
├── .gitignore
├── README.md
└── requirements.txt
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

---

## Server Startup Command

Start the FastAPI development server from the `backend/` root directory:

```powershell
python -m uvicorn app.main:app --reload
```

Interactive API documentation is then available at:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

---

## Available API Endpoints

| Method | Path | Description | Status Code |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Verify that the backend application is running | `200 OK` |
| `GET` | `/health` | Verify service availability | `200 OK` |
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

---

## Phase-Wise Development Roadmap

1. **FastAPI backend initialization** *(Completed)*
2. Supabase PostgreSQL and `pgvector` integration
3. Dataset preparation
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
