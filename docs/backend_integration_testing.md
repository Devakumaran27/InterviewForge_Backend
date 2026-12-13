# Phase 12 — Backend Integration Testing & Reliability Verification

## Overview

Phase 12 verifies the complete backend interview workflow across all 9 FastAPI endpoints, LangGraph adaptive routing, 6 FastMCP protocol tools, durable idempotency/concurrency, restart recovery, all 3 finalized input modes (`text_to_text`, `voice_to_text`, `voice_to_voice`), and JSON/PDF report consistency.

## Real vs Mocked Components (Offline Default)

- **Real Components Exercised:** FastAPI routing (`app/api/routes/interviews.py`), `InterviewAccessService` (HMAC-SHA256 tokens & `X-API-Key`), `InterviewWorkflowService`, `InterviewRecoveryService`, LangGraph `StateGraph` (`interrupt`/`Command(resume=...)`), `MCPClientGateway` + `FastMCP` protocol (`search_questions`, `get_rubric`, `calculate_score`, `check_duplicate_question`, `analyze_skill_gap`, `recommend_resources`), `PDFReportService`, and `pypdf` extraction.
- **Mocked Components (Offline Mode):** `_DemoLangGraphLLM` (0 external Gemini requests) and `_MemoryRepoBundle` + `InMemorySaver` (0 live database writes). Mocked results do not claim live semantic retrieval accuracy.

## Connection-Pool Concurrency Fix

- `PostgresInterviewRepository.acquire_interview_lock` (`app/database/interview_repository.py`) was hardened to release the pool connection back to `AsyncConnectionPool` immediately whenever `pg_try_advisory_lock` returns `False`, preventing bounded pool (`max_size=3`) exhaustion during concurrent requests.

## Live PostgreSQL Integration Results (Executed & Verified)

- **Command:** `$env:INTERVIEWFORGE_RUN_BACKEND_PG_INTEGRATION="1"; .\.venv\Scripts\python.exe -m pytest tests/test_backend_integration.py -v`
- **Result:** `3 passed in 118.22s` against real Supabase PostgreSQL (`interviewforge` schema, 18 tables, migrations `001`–`007`), `AsyncPostgresSaver`, `FastAPI` (`httpx.AsyncClient` + `ASGITransport`), `LangGraph`, `FastMCP` (all 6 tools), and `PDFReportService`, with mocked Gemini (`0` external requests).
- **Cleanup Verified:** `0` leftover rows across `interviews`, `interview_turns`, `competency_scores`, `assessment_reports`, `interview_submissions`, `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`; `630` knowledge records, `130` embeddings, and `10` `checkpoint_migrations` preserved.
- **Mandatory Gate (Phase 13B):** Do not initialize the frontend repository or begin Streamlit until Phase 12, Phase 13, Phase 13A, and manual backend acceptance testing by the project owner are complete.

## Controlled Live Gemini Verification Plan (Optional, Separate Approval)

- **Current Config:** `llm_provider=gemini`, `llm_model=gemini-3.5-flash-lite`, `llm_live_enabled=False`, `llm_free_tier_confirmed=False`, `llm_generation_quota_verified=False`, `llm_max_retries=2`.
- **Prerequisites:** User confirmation of current Google AI Studio Free-tier RPM/TPM/RPD limits and trainer approval for Gemini substitution over Claude.
- **Proposed Smoke Scope:** 3 synthetic generation requests (JD analysis, grounded question generation, candidate answer analysis), `0` automatic retries, `0` embedding requests, no paid fallback. Three smoke requests do not prove full live interview reliability.
