# InterviewForge AI — Technical Skills and Implementation Playbook

Read alongside AGENT.md. The original CFRSI requirements take precedence over optional enhancements.

## Python and FastAPI
- Use small typed functions (target 30–60 physical lines, maximum 60; shorter helpers allowed), Pydantic validation, async database/network calls and shared resource lifecycles.
- Separate validation, orchestration, domain logic and I/O. Reuse existing services. Update scripts/check_function_length.py and its existing boundary tests to enforce 60 lines; retain syntax-error detection and exclusions for vendor/generated code.
- Map validation, not-found, conflict, rate-limit and dependency errors to appropriate API responses. Preserve cancellation. Use bounded timeouts and retries only for transient, safe operations. Return sanitized errors with correlation IDs.

## RAG, LLM, LangChain and LangGraph
- Reuse the existing provider, prompt registry, quota controls, retrieval service and structured output validation. No duplicate clients or paid fallback.
- Retrieve grounded questions with authoritative rubric linkage; exclude duplicates. Reject unsupported reformulations or fall back to the original eligible question. Separate trusted instructions from untrusted JD and answers.
- Evaluate finalized answers only. Off-topic/invalid input does not consume a scored round; explicit unknown is a valid response. Infrastructure failures do not score the candidate. Use deterministic scoring and concise candidate-safe explanations, not hidden reasoning.
- Use LangGraph interrupts and checkpointing; stable session/turn IDs, idempotent resume and atomic state updates. Complete only after at least eight valid scored rounds and the configured target.

## FastMCP and Supabase
- Reuse six tools: search_questions, get_rubric, calculate_score, check_duplicate_question, analyze_skill_gap, recommend_resources. Keep internal tools private; validate inputs and outputs. Use local stdio initially and shared lifecycle resources.
- Use parameterized SQL, migrations, pgvector and least-privilege roles. Enforce session ownership and candidate-safe projections. No raw rubrics, reference answers, credentials or vectors in candidate responses. Public deployment remains blocked until authentication and least-privilege controls are verified.

## n8n Cloud workflow and fallback
- Core path: n8n Cloud Form Trigger (JD + seniority) → validate/normalize → HTTPS Request (via restricted tunnel gateway exposing only `POST /interviews`) → inspect status and response → Form Ending.
- Use credentials/environment configuration rather than embedded secrets. Set request timeouts. Use a stable idempotency key for each submission; backend must enforce uniqueness before retries are enabled.
- Retry transient network failures, 429 and appropriate 5xx responses with bounded backoff (suggested maximum two retries, honor Retry-After). Do not retry invalid input, authentication errors or other permanent failures blindly.
- Route failures using the installed n8n version's supported error-output mechanism. Use an Error Trigger workflow for unhandled execution failures where supported; do not assume it handles every manual/test execution or handled error.
- Return a clear failure message and correlation ID, never a fabricated interview URL. For ambiguous timeout, recover the existing session by idempotency key before attempting creation again. Provide a manual retry/recovery path using the same key. Do not silently switch providers or incur charges.
- Test success, transient recovery without duplicates, and permanent failure with safe user feedback.

## Speech, UI and reports
- Preserve text-to-text, voice-to-text and voice-to-voice. Capture audio continuously while previous chunks are processed; display partial transcript and track preliminary concepts locally. Evaluate only finalized text; do not score accent, pitch or emotion. Provide manual completion and controlled speech failure recovery.
- Use Streamlit in a separate frontend repository. Preserve the core text interview when speech fails, with explicit user feedback. Produce candidate-safe competency dashboard and downloadable PDF from actual scores.
- **Phase 13B — Manual Backend Acceptance Testing:** Do not initialize the frontend repository or start Streamlit development until Phase 12, Phase 13 (n8n), and Phase 13A (speech) are complete and the project owner has personally tested and approved the full backend (REST APIs, AI workflow, RAG, 6 MCP tools, PostgreSQL persistence, restart recovery, n8n workflow/fallback, all 3 modes + parallel listening, JSON/PDF reports, and security/error handling).

## Three-test strategy
For each future feature batch add three focused tests: (1) successful core behavior, (2) invalid input or dependency/security failure, (3) integration, boundary or recovery. Mock external calls by default; preserve existing regression tests. Report any uncovered critical risks and request approval for extra tests. Never weaken existing tests to meet the count.

## Environment and release checks
- Verify `git check-ignore -v .env` and `git ls-files .env` (second command must return no tracked file). Inspect variable names only; never expose values. If a real secret was tracked, stop, report safely and rotate/revoke it; ignoring alone is insufficient.
- Keep `.env.example` tracked with placeholders. Merge appropriate ignore patterns into existing `.gitignore`, not replace it: `.env`, `.env.*`, `!.env.example`, `.venv/`, `venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`, local logs, private audio/transcripts and local n8n state. Preserve intentionally tracked fixtures and sanitized reports. Review nested paths and negation rules.
- Run targeted tests, full pytest regression, updated function-length checker, pip check, git diff --check, focused secret scan and git status. Report real counts and external requests. Use explicit approval before commit/push/merge. Keep documentation minimal and accurate.
