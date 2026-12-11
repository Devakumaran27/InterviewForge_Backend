# Phase 7 — FastMCP Server & Assessment Tool Integration

## 1. Server Overview

- **Server Name:** `InterviewForge AI MCP Server`
- **Selected FastMCP Version:** `fastmcp==4.2.8` (pinned in `requirements.txt`, compatible with Python `3.13.13`, `pydantic==2.14.4`, `fastapi==0.165.2`, `langchain-core==1.9.4`, `anyio==4.16.0`, and `httpx==0.29.0`).
- **Transport:** Local `stdio` (`show_banner=False`, operational logs sent to `stderr`, `stdout` reserved for MCP JSON-RPC protocol messages).
- **Local Startup Command:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_mcp_server.py
  ```
- **Offline Startup/Shutdown Check:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_mcp_server.py --verify-startup
  ```

## 2. Registered Custom Tools (6)

| Tool Name | Access Scope | Reused Backend Component | Purpose |
|---|---|---|---|
| `search_questions` | Internal orchestration | `RetrievalService`, `is_duplicate_question`, `CatalogRepository.get_rubric_by_question` | Retrieve relevant `question_document` candidates with duplicate exclusion and rubric linkage |
| `get_rubric` | Internal orchestration | `CatalogRepository.get_rubric_by_question`, `RubricRecord` | Read-only lookup of question-linked evaluation rubric criteria and partial-credit rules |
| `calculate_score` | Internal orchestration | `RubricEvaluator.calculate_score`, `RubricRecord` | Deterministic 0–100 score calculation against authoritative rubric maximums |
| `check_duplicate_question` | Internal orchestration | `is_duplicate_question`, `normalize_question_text` | Deterministic ID and normalized text duplicate detection |
| `analyze_skill_gap` | Internal orchestration | `KnowledgeGapAnalyzer.analyze` | Prioritize `missing_knowledge`, `partial_understanding`, and `misconception` gaps |
| `recommend_resources` | Candidate-safe | `CatalogRepository.list_candidate_safe_resources`, `RetrievalService`, `OutputSecurityValidator` | Recommend verified free learning resources with validated URLs |

## 3. Lifecycle & Security Controls

- **Dependency Lifecycle:** `app/mcp/dependencies.py` initializes the shared Psycopg async pool and `RetrievalService` once per server lifespan (`create_mcp_dependencies`) and closes them gracefully on shutdown (`close_mcp_dependencies`).
- **Security:** Strict `extra="forbid"` Pydantic schemas (`app/schemas/mcp_tools.py`), `InputSecurityValidator` prompt-injection screening, `OutputSecurityValidator` URL verification, `mask_error_details=True`, parameterized read-only SQL (`read_only_transaction`), and no public unauthenticated HTTP exposure.

## 4. Future LangGraph Integration (Phase 8) & Limitations

- Phase 8 LangGraph nodes will invoke these 6 tools deterministically via local MCP client orchestration while keeping mandatory assessment steps under graph control.
- **Limitations:** Phase 7 protocol integration tests (`tests/test_mcp_integration.py`) use in-memory FastMCP client transport with mocked retrieval/repository dependencies; live Supabase + Gemini retrieval remains separately verified and Phase 5.9 live RAG generation remains deferred.
