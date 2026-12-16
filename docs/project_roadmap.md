# InterviewForge AI — Project Roadmap

## Completed Phases (Backend: `InterviewForge_Backend`)

- **Phase 1:** FastAPI backend initialization, `/`, `/health`, `/health/db`, `/docs`, `/openapi.json`.
- **Phase 2:** Supabase PostgreSQL & `pgvector` (`0.8.2`) integration, migrations `001`–`003`.
- **Phase 3:** Curated & validated interview datasets (`10` JDs, `100` questions, `100` rubrics, `30` learning resources).
- **Phase 4:** RAG ingestion & semantic retrieval (`130` documents, `130` chunks, `130` `768`-dim `gemini-embedding-001` embeddings, `630` total records, benchmark evaluation).
- **Phase 5:** LLM provider abstraction, async `GeminiLLMProvider` (`gemini-3.5-flash-lite`), structured output, versioned prompts (`v1.1.0`), token/quota/ledger controls, RAG-grounded generation, prompt injection/output security, offline evaluation (`290/290` tests), pool stabilization, and `read_only_transaction`. *(Live RAG generation deferred with documented limitations; human review & `NOBYPASSRLS` role pending.)*

## Active & Planned Backend Phases

- **Phase 6 (Completed & Merged `#8`):** Core AI Modules & `langchain-core==1.9.4` Runnable Integration (`JobDescriptionAnalyzer`, `CompetencyExtractor`, `InterviewQuestionGenerator`, `CandidateAnswerAnalyzer`, `RubricEvaluator`, `KnowledgeGapAnalyzer`, `AdaptiveDifficultyEngine`, `FollowUpQuestionGenerator`, `OffTopicDetector`, `DecisionExplanationGenerator`, `BatchBEvaluationPipeline`).
- **Phase 7 (Completed & Merged `#9`):** FastMCP Tool Server (`fastmcp==4.2.8`, `stdio` transport, `search_questions`, `get_rubric`, `calculate_score`, `check_duplicate_question`, `analyze_skill_gap`, `recommend_resources`).
- **Engineering Standards & Technical Debt:** `AGENT.md` and `SKILLS.md` enforce a 60-line maximum (`scripts/check_function_length.py`) on all new and modified Python functions (`0` Phase 7/8 violations). `117` pre-existing Phases 1–6 functions (61–99 lines) are documented as deferred technical debt until core functionality and approved enhancements are operational.
- **Phase 8 (Completed & Merged `#10`):** LangGraph Stateful Interview Orchestration & Adaptive Session Loop (`langgraph==1.3.2`, `interrupt()`/`Command(resume=...)`, `MCPClientGateway`).
- **Phase 9 (Completed & Merged `#11`):** Persistent Cloud Memory (`langgraph-checkpoint-postgres==3.3.0`, `AsyncPostgresSaver`, migrations `004`–`007`, `interviews`, `interview_turns`, `competency_scores`, `assessment_reports`, `interview_submissions`, idempotency, advisory locks, restart recovery).
- **Phase 10 (Completed & Merged `#12`):** Interview REST APIs (`POST /interviews`, `POST /interviews/{id}/start`, `POST /interviews/{id}/answer`, `GET /interviews/{id}`, `GET /interviews/{id}/report`), interview-bound HMAC `Bearer` tokens, `X-API-Key` creation auth, and sanitized HTTP error mapping.
- **Phase 11 (Completed & Merged `#13`):** Downloadable A4 PDF Assessment Reports (`reportlab==5.1.3`, `GET /interviews/{id}/report/pdf`, bounded worker-thread rendering, XML/URL sanitization, `no-store` caching).
- **Phase 12 (Completed & Merged `#14`):** Backend Integration Testing across all 9 endpoints, 6 MCP tools, 8+ adaptive rounds, concurrency/lock-pool hardening, restart recovery, and JSON/PDF consistency (`tests/test_backend_integration.py`).
- **Phase 13 (Completed — Offline Contract & Live n8n Cloud Verified):** n8n Cloud Hiring Manager Form Trigger, `POST /interviews` Header Auth + `idempotency_key`, `onError: "continueErrorOutput"`, execution-local `$runIndex` bounded retries (max 2 retries / 3 attempts), `Automation Error Handler` (`error_handler.json`, live unhandled-error trigger execution deferred), and restricted HTTPS Quick Tunnel gateway (`app/api/tunnel_gateway.py`, `n8n/workflows/`, `tests/test_n8n_integration.py`, `369/369` regression tests passing). Cloudflare Quick Tunnel is temporary and will be replaced or reconsidered during Phase 19 deployment. Local n8n npm package uninstalled.
- **Phase 13B — Manual Backend Acceptance Testing (Mandatory Gate Before Frontend):** After completing Phase 12, Phase 13 (n8n), and Phase 13A (speech), the project owner must personally test the full backend (REST APIs, AI workflow, RAG, 6 MCP tools, PostgreSQL persistence, restart recovery, n8n workflow/fallback including live unhandled-error execution of `error_handler.json`, text-to-text, voice-to-text, voice-to-voice, parallel listening, JSON/PDF reports, and security/error handling) before initializing the frontend repository or starting Streamlit.
- **Phase 10:** ReportLab PDF Assessment Reports & n8n Post-Interview Automation Hooks.
- **Phase 13A:** Multimodal Speech Processing (Voice-to-Text & Voice-to-Voice):
  - Real-time parallel microphone listening while the candidate answers.
  - Concurrent audio capture and incremental transcription.
  - Voice activity detection (VAD) and automatic end-of-speech detection with manual completion fallback.
  - Preliminary local concept tracking during speech, followed by a single final technical evaluation after transcript completion (zero repeated LLM calls on partial transcripts; zero scoring on accent, voice characteristics, or inferred emotions).

## Separate Frontend Repository (`InterviewForge_Frontend`)

- **Phase 14–19:** Separate Streamlit frontend repository integrating Text-to-Text, Voice-to-Text, and Voice-to-Voice interview modes after backend completion.
