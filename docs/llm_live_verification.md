# InterviewForge AI — Controlled Live Gemini API Verification

**Status:** Phase 5.6.1 Stage A & Stage B Complete (`live_verified`, `feature/llm-integration`)
**Verification Run ID:** `live-smoke-f1d7daacf1`
**Selected Model:** `gemini-3.5-flash-lite` (Free Tier, `Default Gemini Project`, no paid billing attached)

---

## 1. Overview & Authorization Gates

Live Gemini verification is governed by `LiveExecutionGuard`, `GenerationQuotaManager`, `GenerationUsageLedger`, and `PersistedLiveRunBudget` in `scripts/verify_llm_live.py`.

- **Default Mode:** `--preflight` (offline only, `0` external API requests).
- **Stage B Authorization Requirements:** Explicit `--confirm-free-tier`, `--confirm-project-quotas`, `--confirm-no-paid-billing`, `--confirm-live-execution`, `--confirm-initial-usage`, `LLM_MAX_RETRIES=0`, `LLM_AUTO_FALLBACK_ENABLED=false`, and `--max-requests 3`.
- **Shared Run Budget:** `PersistedLiveRunBudget` caps total external generation attempts at `3` across all scenarios and persists consumed attempts across restarts.

```powershell
# Stage A: Offline Preflight
.\.venv\Scripts\python.exe scripts/verify_llm_live.py --preflight

# Stage B: Authorized Single-Run Live Smoke Test (max 3 requests, 0 retries)
.\.venv\Scripts\python.exe scripts/verify_llm_live.py --live --max-requests 3 --rpm-limit 15 --tpm-limit 250000 --rpd-limit 500 --confirm-free-tier --confirm-project-quotas --confirm-no-paid-billing --confirm-live-execution --confirm-initial-usage
```

---

## 2. User-Confirmed Free-Tier Quotas & Effective Ceilings

| Dimension | User-Confirmed Limit | Safety Margin | Effective Local Ceiling | Reset Policy |
| :--- | :---: | :---: | :---: | :--- |
| **RPM** | 15 | 20% | 12 | 60s sliding window |
| **TPM** | 250,000 | 20% | 200,000 | 60s sliding window |
| **RPD** | 500 | 20% | 400 | Midnight `America/Los_Angeles` |
| **TPD** | Not applicable | — | — | — |

---

## 3. Actual Stage B Results (`2026-12-10T05:37:31Z`)

| Scenario | Attempts | Status | Input Tokens | Output Tokens | Total Tokens | Provider Latency | E2E Latency | Validation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A: Async Text Generation** | 1 | `PASSED` | 20 | 22 | 42 | 2486.40 ms | 3026.43 ms | `finish_reason=stop` |
| **B: Structured JSON (`LiveVerificationClassification`)** | 1 | `PASSED` | 27 | 58 | 85 | 663.80 ms | 683.01 ms | Strict Pydantic `PASSED` |
| **C: Versioned Prompt (`synthetic.summarization@1.0.0`)** | 1 | `PASSED` | 93 | 23 | 116 | 697.87 ms | 717.35 ms | `finish_reason=stop` |
| **Total** | **3 / 3** | **live_verified** | **140** | **103** | **243** | — | — | **0 retries / 0 uncertain** |

- **Actual Provider-Reported Model Version:** `gemini-3.5-flash-lite` on all 3 scenarios.
- **Persistent Ledger Reconciliation:** `rpd_used=3`, `tpd_used=243`, `uncertain_reservations_count=0` (embedding quota untouched: `0` external embedding requests, `0` `countTokens` requests, `0` model discovery requests).
- **Live Shutdown:** `try/finally` disabled temporary `llm_live_enabled`, closed owned Gemini client and quota manager, and preserved `.env` (`LLM_LIVE_ENABLED` remains unset/`false`).

---

## 4. Limitations, Troubleshooting & Governance

- Three synthetic smoke-test requests do not establish production reliability, SLA latency, or interview assessment accuracy.
- Local quota accounting cannot observe requests made by other applications sharing `Default Gemini Project`.
- **Governance:** CFRSI formal trainer approval for substituting Gemini for Claude and the least-privilege `NOBYPASSRLS` PostgreSQL runtime role gate prior to Phase 10 public APIs remain required.
- **Next:** Phase 5.7 will integrate RAG-grounded generation (`RetrievalService` + `PromptRegistry` + `LLMService`) offline first.
