# Stage B Provider Dispatch-Boundary Audit

- **SDK:** `google-genai` `3.7.0` with `types.HttpRetryOptions(attempts=1)` configured on both `GeminiEmbeddingService` and `GeminiLLMProvider`.
- **Dispatch Guards:** `dispatch_guard` hooks added to `GeminiEmbeddingService` (`_embed` and `embed_documents`) and `GeminiLLMProvider` (`_authorize_execution`), ensuring direct provider calls cannot bypass authorization or persistent budget enforcement.
- **Verification:** `tests/test_stage_b_dispatch_boundary.py` verifies `0` retries and `0` repair calls on HTTP `429`, `500`, `503`, timeouts, and malformed JSON.
