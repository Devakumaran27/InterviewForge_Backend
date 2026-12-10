# Stage B Controlled Live RAG Verification (`rag-live-0b50a45dc9`)

- **Final Status:** `live_stopped_requires_review`
- **Authorized Run:** `rag-live-0b50a45dc9` (draft fingerprint `b6e183ce21b596a6de0e01c1b0f60a7068d8d3a0ebf153a59635e38dcdddf4f8`, scenario fingerprint `b3a79f2c52364af0a07cde0c9fc76ac320a18e7dd946ba415c12ca9f18070135`).
- **Observed Execution:**
  - `Scenario-A` dispatched `1` `gemini-embedding-001` request (`34` est. tokens) and retrieved authorized `resource_document` context from Supabase in a read-only `postgres` transaction.
  - `Scenario-A` dispatched `1` `gemini-3.5-flash-lite` generation request (`est_tokens=1677`, `reserved_tokens=2185`, `latency_ms=1759.20`) and failed with `LLMTruncatedResponseError: Gemini structured output was truncated due to MAX_TOKENS` (`max_output_tokens=256`).
  - Mandatory stopping condition triggered immediately: `0` retries, `0` automatic repairs, Scenarios B–E not executed, `2 / 9` combined attempts consumed (`1 / 5` embedding, `1 / 4` generation).
- **Recommended Next Step:** Increase `max_output_tokens` (e.g., to `768` or `1024`) in a newly reviewed Stage B authorization plan before re-running.

## Stage B.1 Hardening & Recovery Preflight

- Audited all 4 prior CLI invocations (`data/reports/stage_b_previous_execution_audit.json`): invocations 1–3 failed pre-dispatch (`0` API calls); invocation 4 (`rag-live-0b50a45dc9`) consumed `1` embedding + `1` generation = `2` combined attempts and stopped on `LLMTruncatedResponseError` (`MAX_TOKENS` at `max_output_tokens=256`).
- Fixed single-use authorization replay via `PersistedConsumedAuthorizationRegistry`, preserved `LLMUsage` on `LLMTruncatedResponseError`, added `hard_token_ceiling` enforcement, and raised purpose-specific output token budgets to `1024` (`docs/llm_output_token_budgeting.md`).
- Recovery plan (`evaluation/stage_b_recovery_authorization_plan.draft.json`, `approved: false`) awaits explicit user authorization.

## Stage B.2 Live Recovery Attempt (`rag-live-ac5c5080d7`)

- **Final Status:** `blocked_before_live`
- **Stopping Reason:** `init_db_pool()` raised `PoolTimeout` (transient Supabase connection timeout) prior to any provider dispatch (`0` new embedding attempts, `0` new generation attempts, `0` new combined attempts; cumulative Stage B attempts remain `2`).
- **Fix Applied:** Moved `PersistedConsumedAuthorizationRegistry.claim_once()` and `PersistedCombinedRequestBudget.initialize_run()` in `scripts/verify_rag_generation_live.py` to execute *after* `await init_db_pool()` succeeds so transient DB initialization timeouts never consume a single-use authorization fingerprint.

## Stage B.2.1 Database Stabilization & Recovery Preflight

- **Status:** `database_stabilized_recovery_preflight_ready`
- **Root Cause & Fix:** Added `db_pool_init_timeout` (`25.0`s default, `5.0`–`60.0`s bounds) in `app/config.py` / `.env.example`, updated `app/database/connection.py` to pass `db_pool_init_timeout` to `pool.open(wait=True, timeout=...)` and `pool.close(timeout=2.0)` on failure, and added `tests/test_stage_b2_1_db_stability.py`. See `docs/database_connectivity_troubleshooting.md`.
- **Verification:** `3/3` sequential pool stability checks passed; `2/2` FastAPI `run.py` lifespan startups returned `200` on all 5 endpoints (`/`, `/health`, `/health/db`, `/docs`, `/openapi.json`); `verify_database_schema.py` & `verify_ingestion.py` confirmed `630` records and `130` `768`-dim embeddings with `0` errors; `289` pytest tests passed (`pip check` clean).
- **Fresh Unapproved Draft:** `evaluation/stage_b2_1_recovery_authorization_plan.draft.json` (`approved: false`, draft fingerprint `07bcd6f9ccd21278eaef9e7cc277a1a2cf973cf6ed4a7fe6c7d7605575e955ae`, scenario fingerprint `a6e8ed7d328c96f6142e3cf8d2d221ad7bdf51cb61d5adf656bac6a77e4ca299`). Historical `cb4425ca25320afd4d50fcb1847ff68b28739cb2068b3b17d0141de33ab9d080` remains permanently closed.

## Stage B.3 Controlled Live Recovery (`rag-live-d1a2dcd91e`)

- **Final Status:** `live_stopped_requires_review`
- **Authorization:** `07bcd6f9ccd21278eaef9e7cc277a1a2cf973cf6ed4a7fe6c7d7605575e955ae` (claimed after `init_db_pool()` and `read_only_transaction` readiness passed; now permanently closed).
- **Read-Only Retrieval:** Enforced via `read_only_transaction` (`SET TRANSACTION READ ONLY` + `SHOW transaction_read_only = 'on'`) in `app/database/connection.py` and `scripts/verify_rag_generation_live.py`.
- **Execution:** `Scenario-A` completed `1` embedding attempt (`gemini-embedding-001`, `34` est. tokens) and read-only retrieval, then dispatched `1` generation attempt (`llm-4596f29a77d2`, `gemini-3.5-flash-lite`, `est_input_tokens=1677`, `reserved_tokens=2953 <= 3967`, `latency_ms=2257.20`), which failed with `LLMTransientError: Gemini service temporarily unavailable (HTTP 503)`. Mandatory stopping condition triggered immediately (`0` retries, `0` repairs, Scenarios B–E not executed; cumulative Stage B attempts = `4 / 11`).
- **Reports:** `data/reports/stage_b3_*_rag-live-d1a2dcd91e.json`.
