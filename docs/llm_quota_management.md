# InterviewForge AI — Generation Token, Quota, Retry & Live Execution Management

**Status:** Phase 5.6 Offline Implementation & Verification Complete (`feature/llm-integration`)
**Primary Modules:** `app/ai/llm/token_budget.py`, `app/ai/llm/quota_manager.py`, `app/ai/llm/usage_ledger.py`, `app/ai/llm/retry_manager.py`, `app/ai/llm/execution_guard.py`, `app/services/llm_service.py`

---

## 1. Execution Pipeline Architecture

```mermaid
flowchart TD
    Req["Validated LLMRequest / LLMStructuredRequest"] --> TBM["TokenBudgetManager (Heuristic TokenCounter + Margin)"]
    TBM --> Guard["LiveExecutionGuard (Offline Mock vs Fail-Closed Live Gate)"]
    Guard --> Retry["RetryManager (Bounded Attempts, Backoff, Jitter, Deadline)"]
    Retry --> Budget["RequestBudgetController (External vs Mock Counters)"]
    Budget --> Quota["GenerationQuotaManager (RPM/TPM Sliding Window + RPD/TPD)"]
    Quota <--> Ledger["GenerationUsageLedger (Atomic JSON + PID Lock)"]
    Quota --> Provider["BaseLLMProvider / GeminiLLMProvider (Single Concurrency + Timeout)"]
    Provider --> Reconcile["UsageReconciliation (Actual LLMUsage or Conservative Retention)"]
    Reconcile --> Metrics["Request-Scoped GenerationExecutionMetrics"]
```

---

## 2. Token Budgeting & Provider Accounting

- **`TokenBudgetManager` (`app/ai/llm/token_budget.py`):** Estimates input tokens from `system_instruction`, `messages`, `LLMStructuredRequest.response_schema`, and framing overhead using `TokenCounter` (`heuristic_subword_bpe_regex_v1`, `is_exact_api_token_count=False`).
- **Conservative Policy:** Reserves `ceil(estimated_input * (1 + margin)) + max_output_tokens`. Rejects requests exceeding `llm_max_input_tokens`, `llm_max_output_tokens`, or context-window limits (`LLMTokenBudgetExceededError`) without silently truncating prompts or calling provider `countTokens` APIs.
- **Usage Reconciliation:** Uses provider `total_tokens` directly when present (without double-counting `cached_input_tokens` or `reasoning_tokens`). Missing usage after provider dispatch conservatively retains `reserved_tokens` (`UNCERTAIN_CONSUMPTION`).

---

## 3. Quota Isolation, Atomic Reservations & Usage Ledger

- **Generation vs. Embedding Isolation:** Generation quotas use `GenerationQuotaManager` + `data/llm/usage/` (`ledger_<bucket>_<mode>.json`), completely isolated from `app/ai/rag/embeddings/quota_manager.py` (`data/embeddings/quota/`).
- **Atomic Lifecycle:** `RESERVED` -> `DISPATCHED` -> `RECONCILED` / `UNCERTAIN_CONSUMPTION` (or `RELEASED` only when known not to have reached the provider). `asyncio.Lock` is never held while sleeping.
- **Persistent Ledger (`GenerationUsageLedger`):** Uses atomic `tmp` + `os.fsync` + `os.replace` writes and single-process PID locks (`O_CREAT | O_EXCL`). Corrupted or unexpectedly missing live ledgers fail closed (`LLMUsageLedgerError`); interrupted `RESERVED`/`DISPATCHED` entries recover conservatively as `UNCERTAIN_CONSUMPTION`.
- **Operator Recovery:** Use `GenerationUsageLedger.quarantine_corrupted_ledger(path)` to move a corrupted ledger aside safely after inspection.
- **Local Scope Caveat:** Local accounting tracks only this application process and cannot observe requests made by other applications sharing the same provider project.

---

## 4. Bounded Retry, Retry-After & Concurrency Ownership

- **`RetryManager` (`app/ai/llm/retry_manager.py`):** Retries only `retryable=True` failures (temporary `429`, `500`/`502`/`503`/`504`, network failures, eligible timeouts) with exponential backoff, jitter, `Retry-After` parsing (numeric + HTTP-date), overall execution deadline, external request budget enforcement, and fresh quota reservation per attempt.
- **Never Retried:** `400`, `401`, `403`, `404`, confirmed daily quota exhaustion, safety refusals, schema/JSON/Pydantic/truncation validation errors, `asyncio.CancelledError`, and exhausted request budgets.
- **Concurrency & Deadlines:** `LLMService` and `GeminiLLMProvider` coordinate via `manages_own_concurrency`/`manages_own_timeout` so semaphores are never double-acquired and are never held during quota waits or retry backoff.
- **Circuit Breaker Decision:** Deferred to Phase 5.8/6+ (`app/ai/llm/circuit_breaker.py` if needed); bounded `RetryManager`, `GenerationQuotaManager`, and `GenerationRequestBudget` already prevent retry storms without extra state-machine complexity.

---

## 5. Free-Tier Protection & Live Authorization

- **Unverified Provider Limits:** `LLM_GENERATION_RPM_LIMIT`, `LLM_GENERATION_TPM_LIMIT`, `LLM_GENERATION_RPD_LIMIT`, and `LLM_GENERATION_TPD_LIMIT` remain unconfigured in `.env.example` until confirmed in Google AI Studio.
- **`LiveExecutionGuard`:** Requires `LLM_LIVE_ENABLED=true`, explicit trusted authorization, Phase 5.6 live activation unlock (currently locked), `LLM_AUTO_FALLBACK_ENABLED=false`, `LLM_FREE_TIER_ONLY=true`, `LLM_FREE_TIER_CONFIRMED=true`, verified quota limits, active ledger, and positive `GenerationRequestBudget`. Local config alone cannot guarantee provider billing behavior.

---

## 6. Offline Verification & Governance

```powershell
.\.venv\Scripts\python.exe scripts/test_llm_quota_retry.py
.\.venv\Scripts\python.exe -m pytest -v
```

- **Live Verification Completed (Phase 5.6.1):** Stage B verified `3/3` live requests (`rpd_used=3`, `tpd_used=243`, `uncertain_reservations_count=0`) using confirmed limits (`RPM=15`, `TPM=250,000`, `RPD=500`) and then disabled live execution. See [docs/llm_live_verification.md](llm_live_verification.md).
- **Governance:** CFRSI formal trainer approval for Gemini as primary development LLM and the least-privilege `NOBYPASSRLS` PostgreSQL runtime role gate prior to Phase 10 public APIs remain required.
