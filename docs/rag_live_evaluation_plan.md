# Phase 5.9.11 – Controlled Live RAG Evaluation Plan (Stage B Pending)

## Proposed Scenarios (5)
1. **Scenario-A:** Grounded technical generation (`internal_assessment`, `1.1.0`)
2. **Scenario-B:** Citation correctness (`candidate_question`, `1.1.0`)
3. **Scenario-C:** Candidate-safe question context (`candidate_question`, `1.1.0`)
4. **Scenario-D:** Candidate-safe resource context (`candidate_resource`, `1.1.0`)
5. **Scenario-E:** Insufficient-context abstention (`candidate_question`, `1.1.0`, `0` generation calls)

## Proposed Maximum Ceilings
- Embedding attempts: `5`
- Generation attempts: `5`
- Combined external attempts: `10`
- Automatic retries: `0`
- Concurrency: `1`
- `countTokens` / model discovery / fallback requests: `0`

## Authorization Gate
Stage B is **not authorized** by Stage A. Explicit user confirmation of current free-tier status, no paid billing, current Gemini generation and embedding quotas, API key project association, zero initial usage, and explicit `--authorize-live-run` approval are required before running `scripts/verify_rag_generation_live.py --live`.
