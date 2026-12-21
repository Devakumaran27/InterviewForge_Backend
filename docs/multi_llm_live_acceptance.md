# Phase 13D.5 — Multi-LLM Live Acceptance Readiness Guide

## 1. Preserved Legacy Ledgers (Do Not Reset)
- `data/llm/usage/live_acceptance_budget.json`: Generation `20/20`, Embeddings `9/12`.
- `data/llm/voice_usage/voice_ledger_gemini_live.json`: STT `2/5`, TTS `2/5`.
- Multi-LLM live acceptance uses a separate ledger (`data/llm/usage/multi_llm_acceptance_budget.json`) defaulting to `MULTI_LLM_LIVE_MAX_REQUESTS=0`.

## 2. Owner Account Verification Checklist (Required Before Phase 13D.5)
Verify in Google AI Studio, Groq Console, and NVIDIA NIM (`build.nvidia.com`):
1. Available free-tier model IDs (`LLM_MODEL`, `GROQ_LLM_MODEL`, `NVIDIA_LLM_MODEL`).
2. Free-tier eligibility and confirmation that no paid billing / auto-overage is attached.
3. Exact RPM, TPM, and RPD limits and quota reset semantics (UTC vs. Pacific Time vs. sliding window).
4. Model-specific `strict` JSON schema and native tool-calling support (`*_STRICT_SCHEMA_VERIFIED`, `*_TOOL_CALLING_VERIFIED`).
5. Provider data handling policies (use synthetic data only).

## 3. Required Environment Flags for Live Multi-LLM Acceptance
Set via PowerShell session variables (never commit secrets):
- Global: `LLM_LIVE_ENABLED=true`, `LLM_LIVE_EXPLICIT_AUTHORIZED=true`, `LLM_FREE_TIER_ONLY=true`, `LLM_FREE_TIER_CONFIRMED=true`, `LLM_NO_PAID_BILLING_CONFIRMED=true`, `MULTI_LLM_ENABLED=true`, `MULTI_LLM_LIVE_MAX_REQUESTS=<approved_cap>`.
- Gemini: `LLM_GENERATION_QUOTA_VERIFIED=true`, `LLM_GENERATION_RPM_LIMIT`, `LLM_GENERATION_TPM_LIMIT`, `LLM_GENERATION_RPD_LIMIT`.
- Groq: `GROQ_ENABLED=true`, `GROQ_LLM_MODEL`, `GROQ_ACCOUNT_VERIFIED=true`, `GROQ_FREE_TIER_CONFIRMED=true`, `GROQ_NO_PAID_BILLING_CONFIRMED=true`, `GROQ_QUOTA_VERIFIED=true`, `GROQ_RPM_LIMIT`, `GROQ_TPM_LIMIT`, `GROQ_RPD_LIMIT`, `GROQ_STRICT_SCHEMA_VERIFIED`, `GROQ_TOOL_CALLING_VERIFIED`.
- NVIDIA: `NVIDIA_ENABLED=true`, `NVIDIA_LLM_MODEL`, `NVIDIA_ACCOUNT_VERIFIED=true`, `NVIDIA_FREE_TIER_CONFIRMED=true`, `NVIDIA_NO_PAID_BILLING_CONFIRMED=true`, `NVIDIA_QUOTA_VERIFIED=true`, `NVIDIA_RPM_LIMIT`, `NVIDIA_TPM_LIMIT`, `NVIDIA_RPD_LIMIT`, `NVIDIA_STRICT_SCHEMA_VERIFIED`, `NVIDIA_TOOL_CALLING_VERIFIED`.

## 4. Request Estimate & Recommended Finite Budget
- Round 3 recovery (`int_b2feb58fe109e3a1`, `q_cp_27f5eb95647d`): `1` `answer_evaluation` request (`2–3` worst case with retry/fallback).
- Controlled fallback & provider smoke verification (Gemini `GENERAL`, Groq `TOOL_CALLING`, NVIDIA `MCP_REASONING` + offline-injected fallback): `3–4` requests.
- **Recommended Finite Acceptance Budget (`MULTI_LLM_LIVE_MAX_REQUESTS`):** **`10`** (sufficient for Round 3 Voice-to-Voice recovery + multi-provider verification with retry headroom).
