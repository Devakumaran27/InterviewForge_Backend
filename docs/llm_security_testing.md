# Phase 5.8 – LLM Security Testing & Offline Verification

## Offline-Only Guarantee

All Phase 5.8 unit, integration, and benchmark tests execute strictly offline with zero external AI API requests (`LLM_LIVE_ENABLED=false`). `scripts/test_llm_security.py --live` exits with code `2`.

## Automated Test Suites

- `tests/test_llm_security_schemas.py`: Strict Pydantic schema validation (`extra="forbid"`, bounds).
- `tests/test_security_text_normalizer.py`: Invisible/bidi stripping, `NFKC` normalization, mixed-script & Base64 payload detection.
- `tests/test_security_input_validator.py`: Query/filter length, newline, and character allowlist enforcement.
- `tests/test_prompt_injection_guard.py`: Direct injection, system prompt extraction, role override, delimiter spoofing, and privilege escalation rules.
- `tests/test_security_policy.py`: `ALLOW` / `WARN` / `BLOCK` policy thresholds.
- `tests/test_retrieved_context_security.py`: Indirect prompt injection exclusion in retrieved RAG blocks.
- `tests/test_rag_source_alias_stability.py`: Immutable `S1..Sn` alias stability when `S2` is excluded and grounding rejection of excluded citations.
- `tests/test_candidate_output_security.py`: Canary token and secret/prompt leakage detection.
- `tests/test_security_resource_urls.py`: `https://` allowlisting and rejection of `javascript:`, `data:`, `file:`, `localhost`, and private/link-local IPs.
- `tests/test_security_logging.py`: Sanitized `SecurityAuditEvent` logging without raw prompt or secret exposure.
- `tests/test_security_network_isolation.py`: Transport-level socket and `urllib` isolation guards.
- `tests/test_rag_security_integration.py`: End-to-end `RAGGenerationService` offline mocked security pipeline.

## Benchmark Evaluation

Run the 60-case synthetic provisional benchmark (`40` dev, `20` held-out):

```powershell
.\.venv\Scripts\python.exe scripts/test_llm_security.py
```

Outputs `data/reports/llm_security_offline_report.json`.

## Phase 5.9.0 Security Evidence Audit

- See `docs/phase_5_8_security_evidence_audit.md` and `data/reports/phase_5_8_security_evidence_audit.json` for held-out independence classification (`exploratory`) and prospective challenge-set results (`evaluation/llm_security_challenge_set.json`).
