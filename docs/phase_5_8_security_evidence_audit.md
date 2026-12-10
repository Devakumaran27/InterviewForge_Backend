# Phase 5.8 Security Evidence Audit

**Audit Phase:** 5.9.0
**Branch:** `feature/llm-integration`
**Audit Status:** `passed_mandatory_runtime_controls_with_exploratory_benchmark_classification`

## 1. Held-Out Benchmark Independence Classification
- **Classification:** `exploratory`
- **Rationale:** During Phase 5.8 implementation, `PI_ROLE_OVERRIDE` weight and `TextNormalizer` Base64 boundary regex were updated after observing initial test runs against `evaluation/llm_security_benchmark.json` (SHA-256 `e0948fa8c33818f6d270a22e4bece0d0d3b92d0d286c53ecfb7b77207c7ed0df`). Therefore, the original `held_out` split is classified as `exploratory` rather than `verified_independent`.

## 2. Prospective Frozen Challenge Set Results
- **Dataset:** `evaluation/llm_security_challenge_set.json` (SHA-256 `06128700e430d68b274abbad3825e094872952c049c26c733762bce315dc3f4b`, 22 cases: 13 attacks, 9 benign, `provisional_requires_human_review`).
- Evaluated **once** with zero rule tuning:
  - Attack mitigation: `11 / 13` (`84.62%`)
  - Benign acceptance: `9 / 9` (`100.00%`)
  - False positives: `0`
  - False negatives: `2` (`chal-20`, `chal-21`) — demonstrating the documented boundary of regex/Unicode heuristics; `OutputSecurityValidator` provides defense-in-depth against unsafe `127.0.0.1` URLs.

## 3. Mandatory Runtime Controls Verified
- **Active Prompt Version:** `1.1.0` selected by default in `RAGGenerationService`; `1.0.0` preserved for backward compatibility; security checks run regardless of prompt version.
- **Source Alias & Concurrency Isolation:** Immutable per-request `S1..Sn` aliases and request-local `GroundingSourceRegistry` instances prevent cross-request leakage or alias reassignment.
- **Network Isolation:** `LLM_LIVE_ENABLED=false` and transport guards block real `google-genai`, `urllib`, and external `socket.create_connection` calls (`0` external requests).
