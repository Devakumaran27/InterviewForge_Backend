# Phase 13 — n8n Cloud Automation & Restricted HTTPS Gateway

## Overview

Per trainer requirements, Phase 13 uses **n8n Cloud** (free trial / institution access, no paid subscription, no local n8n installation) integrated with the InterviewForge FastAPI backend via a restricted temporary HTTPS tunnel (`Cloudflare Quick Tunnel` + `create_restricted_n8n_gateway`).

## Exported Cloud Workflows

1. [interview_setup.json](file:///c:/Users/Kerthika%20M/Documents/AI%20Project/InterviewForge/backend/n8n/workflows/interview_setup.json) (`InterviewForge AI — Hiring Manager Interview Setup`):
   - **Form Trigger:** `job_description`, `target_role`, `seniority` (`junior`/`mid`/`senior`), `planned_rounds` (`8..15`), `hiring_request_id`.
   - **Validation (`Validate and Normalize Input` + `Input Valid?`):** Normalizes whitespace and routes invalid input to `Form Ending - Validation Error`.
   - **HTTP Request (`Create Interview (FastAPI)`):** Targets configurable HTTPS placeholder `https://REPLACE-WITH-YOUR-TUNNEL-URL.trycloudflare.com/interviews`, uses n8n Header Auth (`X-API-Key` -> `INTERVIEW_API_KEY`, `id: CONFIGURE_IN_N8N`), sends `$('Validate and Normalize Input').first().json.request_body` directly so retries never lose the original payload or `idempotency_key`, `timeout: 15000ms`, `neverError: true`, `fullResponse: true`, AND `onError: "continueErrorOutput"` so **both** HTTP errors and transport/timeout exceptions route into `Classify HTTP Response`.
   - **Retry Counter Fix (`Classify HTTP Response`):** Uses n8n's execution-local `$runIndex` (`0` on initial attempt, `1` on first retry, `2` on second retry) instead of `$getWorkflowStaticData`, ensuring reliable, concurrency-safe retry bounding (strictly 1 initial + max 2 retries = 3 attempts) in both manual test executions and production executions even though `HTTP Request` overwrites `$json`. Exhausted retries route to `Form Ending - Controlled Failure`.
   - **Routing:** `200`/`201` (validated payload) -> `Form Ending - Interview Created` (no tokens in URLs); permanent failures (`400`/`401`/`403`/`404`/`409`/`422`) -> `Form Ending - Controlled Failure`; transient/transport failures (`0`/`429` honoring `Retry-After`/`502`/`503`/`504`) -> `Bounded Retry Wait` (max 2 retries reusing the exact same `idempotency_key`), then `Form Ending - Controlled Failure`.
   - **Retention:** `saveDataErrorExecution: "none"`, `saveDataSuccessExecution: "none"`, `saveManualExecutions: false`.

2. [error_handler.json](file:///c:/Users/Kerthika%20M/Documents/AI%20Project/InterviewForge/backend/n8n/workflows/error_handler.json) (`InterviewForge AI — Automation Error Handler`):
   - `Workflow Error Trigger` -> `Sanitize Error Context` (`workflow_name`, `execution_id`, `error_category`, `safe_timestamp`, `request_id`).

## Restricted Cloud-to-Backend Connectivity (`Cloudflare Quick Tunnel`)

- `app/api/tunnel_gateway.py` (`create_restricted_n8n_gateway`) exposes **only** `POST /interviews` (32 KB payload cap, 20 req/min sliding-window rate limit, `X-API-Key` preserved) and returns `403` on `/docs`, `/openapi.json`, `/health/db`, `/interviews/{id}/*`, and internal interfaces.
- **Temporary Tunnel Note:** Cloudflare Quick Tunnel is temporary for local-backend-to-n8n-Cloud testing and demonstration, and will be replaced or reconsidered during **Phase 19 deployment** without changing the current backend architecture. Quick Tunnel URLs are ephemeral (change on every restart) and must never be committed to Git. Do not start a public tunnel without project owner approval.

## Manual n8n Cloud Setup

1. Sign in to n8n Cloud (verify free trial / institution quota limits).
2. Import `n8n/workflows/error_handler.json` and `n8n/workflows/interview_setup.json`.
3. Create **Header Auth** credential `InterviewForge Hiring Manager API Key` (`Name: X-API-Key`, `Value: <INTERVIEW_API_KEY>`). Never upload `.env`.
4. Replace `https://REPLACE-WITH-YOUR-TUNNEL-URL.trycloudflare.com/interviews` with your active Quick Tunnel HTTPS URL (keep TLS verification enabled).
5. Associate `InterviewForge AI — Automation Error Handler` in workflow settings and verify execution data retention is `none`.
6. Test Form Trigger (valid request, invalid input, simulated transient failure) and activate workflow for demonstration.

## Manual n8n Cloud Verification Evidence

- **Interview Creation & Idempotent Replay (`IF-CLOUD-TEST-001`):** Created `int_530369a2b52ff6d2` (`created`, `8` rounds) after recovering from a transient `503` on attempt 1; second submission with `IF-CLOUD-TEST-001` returned the same `int_530369a2b52ff6d2` (`1` row in Supabase).
- **Client-Side Validation (`IF-CLOUD-INVALID-001`):** `planned_rounds=5` rejected at `Form Ending - Validation Error` without calling FastAPI.
- **Controlled `502` Failure & Bounded Retry (`IF-CLOUD-FAILURE-002`):** `Create Interview (FastAPI)` executed `3` times (`1` initial + `2` `Bounded Retry Wait` cycles), routing to `Form Ending - Controlled Failure` with `http_502_exhausted` and zero infinite loop (`0` Supabase rows created).
- **Manual Recovery After Gateway Restart (`IF-CLOUD-FAILURE-002`):** After restarting the restricted gateway, resubmitting `IF-CLOUD-FAILURE-002` succeeded on `1` HTTP attempt (`0` retries), creating `int_bd9dd2b05c415c76` (`created`, `8` planned rounds, `0` completed scored rounds) via `Form Ending - Interview Created`. Supabase read-only verification confirmed exactly `2` interviews (`int_530369a2b52ff6d2` and `int_bd9dd2b05c415c76`) and `0` rows for `IF-CLOUD-INVALID-001`.
- **Error Handler Workflow (`error_handler.json`):** Exported and validated (`Workflow Error Trigger` -> `Sanitize Error Context`, execution data retention `none`). Live n8n Cloud execution of `error_handler.json` on an unhandled active-workflow error has **not** yet been tested (all tested failures were handled inline by `interview_setup.json`) and is explicitly recorded as a **mandatory Phase 13B manual backend acceptance item**.
- **Offline Contract Tests (`tests/test_n8n_integration.py`):** `3 passed` (`0` external Gemini calls).
- **Mandatory Gate (Phase 13B):** Do not initialize the frontend repository or begin Streamlit until Phase 13A (speech) and full manual backend acceptance testing (including live unhandled-error execution of `error_handler.json`) are complete.
