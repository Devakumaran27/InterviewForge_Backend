# InterviewForge AI — Agent Instructions

## Mission and priorities
- Complete the original CFRSI Adaptive Interview Simulator (Project 09) first. Consult the original assignment before changing scope; its requirements take precedence over enhancements.
- Deliver hiring-manager JD and seniority intake through n8n Cloud Form Trigger, adaptive interview based on actual answers, at least eight valid scored Q&A rounds, visible concise follow-up explanations, graceful off-topic redirection, competency scores and downloadable PDF.
- Preserve the approved enhancements: RAG, LangChain, LangGraph, six FastMCP tools, persistent Supabase memory, Streamlit, text-to-text, voice-to-text, voice-to-voice and parallel listening. Implement enhancements after the corresponding core requirement works.
- Target completion by 16 December 2026. Use free-tier or local tools only. Gemini substitution for the assignment's Claude API requires trainer approval; do not claim approval or enable paid billing.

## Mandatory engineering rules
1. Target 30–60 physical source lines per Python function or method; hard maximum 60. Short natural helpers are allowed. Count signature, docstrings, comments and blank lines using AST start/end lines. Include async, nested, test and script functions. Never pad or compress code to game the limit.
2. Use typed contracts, clear names, async I/O, dependency injection and existing business logic. Avoid needless abstractions.
3. Validate inputs at boundaries. Handle expected errors explicitly; preserve cancellation, timeouts and original causes. Log sanitized operational context; never log secrets, raw candidate answers or hidden assessment content. Never turn infrastructure failures into candidate scores.
4. Implement n8n failure branches, bounded retries for transient failures and a safe manual recovery path. Prevent duplicate interview creation using a stable idempotency key. Never silently swallow failures.
5. Add exactly three focused new tests per future feature implementation batch: success, failure/security, and integration or recovery. Preserve all existing tests; request approval for essential additional coverage. Do not delete the four already completed Phase 7 tests.
6. Check `.env` is ignored and untracked, `.env.example` contains placeholders only, and `.gitignore` covers local secrets, environments, caches and generated private artifacts. Never overwrite actual credentials or print their values.

## Workflow
- Read AGENT.md and SKILLS.md before every phase. Inspect actual source and package metadata before coding. Backend first; frontend in a separate repository.
- Start from synchronized main on a feature branch. Implement, run targeted tests, full regression, function audit, pip check and git diff --check. Review staged files and reports for secrets.
- Stop for user approval before commit/push; open PR, review, squash merge, delete remote branch, sync main, verify tree equality before deleting local branch. Preserve existing documentation stash unless separately approved.
- **Phase 13B — Manual Backend Acceptance Testing (Mandatory Gate):** After completing Phase 12, Phase 13 (n8n), and Phase 13A (speech), the project owner must personally test the entire backend (REST APIs, AI interview workflow, RAG retrieval, 6 MCP tools, PostgreSQL persistence, restart recovery, n8n workflow/fallback, text-to-text, voice-to-text, voice-to-voice, parallel listening, JSON assessment, PDF download/visual inspection, and security/error handling) before initializing the frontend repository or starting Streamlit development.
- Report actual results, changed files, blockers and deferred checks. Do not claim live or production readiness from mocked tests.

## Current transition
Phase 7 is implemented but not yet committed (reported 351 tests passing; previous 100-line audit maximum 99). Add these instruction files before closure. Update the existing checker to 60 and audit the repository; report violations and refactor scope. Do not silently rewrite the entire repository or delete existing tests to meet the new standard. Obtain approval for a separate legacy-refactoring batch if needed; enforce 60 on all new/changed functions now and close remaining violations explicitly before claiming full compliance.
