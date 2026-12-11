# Phase 9 — Persistent Interview Memory

## Overview

Phase 9 adds durable PostgreSQL persistence and restart recovery to the LangGraph adaptive interview workflow inside the private `interviewforge` schema on Supabase PostgreSQL.

## Dependency & Checkpointer Architecture

- **Package:** `langgraph-checkpoint-postgres==3.3.0` (compatible with `langgraph==1.3.2`, `langgraph-checkpoint==4.3.2`, `psycopg==3.3.9`, `psycopg-pool==3.3.3`).
- **Lifecycle Manager:** `app/ai/agents/checkpoint.py` (`PostgresCheckpointManager`) opens a bounded `AsyncConnectionPool` (`min_size=1`, `max_size=2`) with `autocommit=True`, `prepare_threshold=0`, `row_factory=dict_row`, and `options="-c search_path=interviewforge,public"`.
- **Official Checkpoint Tables:** `AsyncPostgresSaver.setup()` creates `checkpoint_migrations`, `checkpoints`, `checkpoint_blobs`, and `checkpoint_writes` inside `interviewforge` (never in `public`). `setup_once()` is executed once during schema setup, not on every interview request.
- **No Silent Fallback:** `build_interview_graph(..., require_persistent_checkpointer=True)` raises `ValueError` if a persistent checkpointer is missing rather than silently falling back to `InMemorySaver`.

## Database Schema & Migrations

- `migrations/004_interview_sessions.sql`: `interviewforge.interviews` and `interviewforge.interview_turns` (including `uq_interview_turns_submission` on `(interview_id, submission_id)` and partial unique index `uq_interview_turns_scored_round` on `(interview_id, round_number) WHERE consumed_scored_round = TRUE`, allowing multiple off-topic attempts while preventing duplicate scored rounds).
- `migrations/005_interview_persistence.sql`: `interviewforge.competency_scores`, `interviewforge.assessment_reports` (unique `interview_id`), and `interviewforge.interview_submissions`.
- `migrations/006_interview_security.sql`: Indexes, schema/table `REVOKE ALL` from `PUBLIC, anon, authenticated`, and RLS `deny_anon_all` / `deny_authenticated_all` policies on all new application tables and LangGraph checkpoint tables.
- `migrations/007_interview_turn_input_modes.sql`: Aligns `interview_turns.answer_input_mode` check constraint with `AnswerInputMode` (`text_to_text`, `voice_to_text`, `voice_to_voice`).

## Verification Distinction (Offline vs Live PostgreSQL)

- **Offline Regression (`pytest -q`):** `357 passed` using in-memory repository doubles for `tests/test_persistent_memory.py`.
- **Live PostgreSQL Integration (`INTERVIEWFORGE_RUN_PG_INTEGRATION=1`):** `3 passed` against Supabase PostgreSQL + `AsyncPostgresSaver` (mocked Gemini LLM, `0` external Gemini calls).
- **Live DB Restart Recovery Demo (`scripts/demo_persistent_interview.py --live-db`):** Recovered at round `3`, completed `8` scored rounds (`overall_score=80.0`), cleaned up synthetic rows, preserved `630` knowledge-base records.

## Idempotency, Concurrency & Reconciliation

- **Per-Interview Lock:** `PostgresInterviewRepository.acquire_interview_lock` uses PostgreSQL session advisory locks (`pg_try_advisory_lock(hashtextextended(interview_id, 0))`) with bounded timeout and guaranteed unlock in `finally`.
- **Idempotency:** Each `submit_answer` registers `(interview_id, submission_id)` with a SHA-256 `payload_fingerprint`. Repeating a completed submission returns the stored `candidate_safe_result`; reusing `submission_id` with a different payload raises `SubmissionConflictError`; targeting an inactive question raises `StaleQuestionError`; submitting to a completed interview raises `InterviewCompletedError`.
- **Authoritative State & Reconciliation:** LangGraph's PostgreSQL checkpoint is the authoritative workflow state; relational tables are recoverable projections reconciled by `InterviewRecoveryService.reconcile_from_checkpoint` because LangGraph checkpoint writes and application repository writes do not share one atomic database transaction.

## Security & Remaining Deployment Limitations

- All SQL queries use parameterized psycopg placeholders; `DATABASE_URL` and candidate raw answers are never logged.
- Existing `postgres` / `service_role` connections have `BYPASSRLS`; RLS alone does not protect requests executed through a `BYPASSRLS` role. Dedicated least-privilege `NOBYPASSRLS` runtime roles and principal-bound authorization remain required before public production deployment.
