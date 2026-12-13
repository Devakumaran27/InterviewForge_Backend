# Phase 10 — Interview REST API Documentation

## Overview

Phase 10 exposes a thin asynchronous FastAPI REST layer (`app/api/routes/interviews.py`) over `InterviewWorkflowService`, `InterviewRecoveryService`, `PersistenceRepositories`, and `InterviewAccessService`.

## Endpoints

1. `POST /interviews` (`201 Created`): Hiring-manager session creation (`X-API-Key` header). Validates JD length, seniority (`junior`/`mid`/`senior`), `planned_rounds` (`8..INTERVIEW_MAX_SCORED_ROUNDS`), prompt-injection scan (`PromptInjectionDetector`), and `idempotency_key` for future n8n retries. Issues a short-lived HMAC-SHA256 `access_token` bound to `interview_id`.
2. `POST /interviews/{interview_id}/start` (`200 OK`): Candidate session start (`Authorization: Bearer <token>`). Executes JD analysis, competency extraction, RAG retrieval, MCP tool selection, and pauses at Q1. Repeated calls return the existing Q1 without regenerating or advancing rounds.
3. `POST /interviews/{interview_id}/answer` (`200 OK`): Submits finalized text/transcript (`text_to_text`, `voice_to_text`, `voice_to_voice`; rejects `is_finalized=false`). Uses durable `submission_id` idempotency, per-interview PostgreSQL advisory locking, off-topic redirection without consuming scored rounds, and `409` on conflicting payloads or stale `question_id`.
4. `GET /interviews/{interview_id}` (`200 OK`): Reconciles and returns candidate-safe status, current question, round progress, and `CandidateTurnProjection` history (never exposing reference answers, expected concepts, or rubrics).
5. `GET /interviews/{interview_id}/report` (`200 OK`): Returns the persisted final assessment (`409` if the interview is not yet completed).
6. `GET /interviews/{interview_id}/report/pdf` (`200 OK`): Streams an in-memory A4 PDF (`Content-Type: application/pdf`, `Content-Disposition: attachment`, `Cache-Control: no-store`; `409` if incomplete).

## Authentication, CORS & Future Integrations

- **Hiring-Manager Auth (`X-API-Key`):** Verified via constant-time `hmac.compare_digest` against `INTERVIEW_API_KEY`. Never exposed to the Streamlit browser client.
- **Candidate Session Auth (`Authorization: Bearer <token>`):** HMAC-SHA256 token signed with `INTERVIEW_TOKEN_SECRET`, bound to a single `interview_id` with `INTERVIEW_TOKEN_TTL_SECONDS` expiry. Never placed in URL query parameters.
- **Future n8n Integration:** n8n calls `POST /interviews` with `X-API-Key` and `idempotency_key`, then exchanges or delivers a short-lived candidate invitation link to Streamlit rather than embedding `INTERVIEW_API_KEY` or long-lived tokens in URLs.
- **CORS:** Configured via `INTERVIEW_CORS_ORIGINS` (default `["http://localhost:8501"]`, no wildcard `*` with credentials).
- **Security Limitation:** Public production deployment remains blocked until least-privilege `NOBYPASSRLS` database roles and principal-bound authorization are verified.
