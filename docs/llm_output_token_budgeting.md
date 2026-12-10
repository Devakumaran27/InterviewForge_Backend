# Phase 5.9 Stage B.1 – Purpose-Specific Output Token Budgeting

- **Global Default Preserved:** `LLM_MAX_OUTPUT_TOKENS=2048` in `app/config.py` and existing lightweight smoke tests remain unchanged.
- **Purpose-Specific RAG Budgets (`RAGGenerationConfiguration`):**
  - `candidate_resource_max_output_tokens`: `1024`
  - `candidate_question_max_output_tokens`: `1024`
  - `internal_assessment_max_output_tokens`: `1024`
  - Insufficient-context abstention: `0` (no generation dispatched)
- **Truncation Usage Preservation:** `LLMTruncatedResponseError` now preserves `usage` (`LLMUsage`), `finish_reason`, and `request_id`, and `RetryManager` reconciles non-null usage on failure.
- **Hard Token Ceiling Enforcement:** `RAGGenerationService.generate(..., hard_token_ceiling=...)` fails closed before provider dispatch if `reserved_tokens > hard_token_ceiling`.
