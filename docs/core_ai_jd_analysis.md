# Phase 6.2 — LangChain Integration & Job Description Analyzer

## 1. Architecture & Dependency Verification

- **`langchain-core==1.9.4`** installed and pinned in `requirements.txt` (MIT license, `Requires-Python: >=3.11.0,<4.0.0`, compatible with Python `3.13.13` and `pydantic==2.14.4` without modifying any existing dependency pins).
- **Single Gemini Provider Preserved:** No `langchain-google-genai`, `langchain`, `langgraph`, or `fastmcp` packages are installed. All LLM calls flow through `app/ai/core/langchain_adapter.py` (`RunnableLambda` / `RunnableSequence`) into `LLMService.generate_structured_from_rendered_prompt`, preserving `PromptRegistry`, `TokenBudgetManager`, `GenerationQuotaManager`, `RetryManager`, and `LiveExecutionGuard`.
- **Offline Tracing Isolation:** `LANGCHAIN_TRACING_V2=false` and `LANGSMITH_TRACING=false` are enforced in offline tests and `scripts/test_core_ai.py`.

## 2. `domain_weights` Responsibility Decision

- `JobDescriptionAnalysisResult` includes `domain_weights: dict[str, float] | None = None` as an **optional** compatibility field.
- Computing final competency and domain weights belongs to **Phase 6.3 (`CompetencyExtractor`)**, not raw JD parsing. `JobDescriptionAnalyzer` focuses strictly on grounded extraction of `role_title`, `seniority` (`easy`, `medium`, `hard`, or `unknown`), `required_skills`, `preferred_skills`, `responsibilities`, `experience_requirements`, `evidence_quotes`, and `conflicting_signals`.

## 3. Hardened Contracts & Security

- **Multimodal (`UnifiedCandidateAnswer`):** Supports `text_to_text`, `voice_to_text`, and `voice_to_voice` with `is_finalized=True` enforcement (rejecting partial transcripts), `was_manual_completion`, and `extra="forbid"` (excluding audio metadata, accent, pitch, and inferred emotion).
- **Prompt (`core_ai.jd_analysis` v`1.0.0`):** Wraps `raw_jd_text` and `target_role` in `<untrusted_job_description>` and `<untrusted_target_role>` tags with deterministic `template_fingerprint`.
- **Grounding & Security:** `JobDescriptionAnalyzer` enforces `InputSecurityValidator` (`PromptInjectionBlockedError`), `OutputSecurityValidator` (`OutputSecurityError`), deterministic skill grounding against `raw_jd_text`, fabricated `evidence_quotes` rejection (`JobDescriptionExtractionError`), and conflicting seniority signal detection.

## 4. HTTP 503 Investigation (`gemini-4-hydrogen-medium`)

- **Finding:** `InterviewForge_Backend` configures `llm_model="gemini-3.5-flash-lite"` (`app/config.py`) and has zero references to `gemini-4-hydrogen-medium` or `gemini-4` across all tracked files, logs, and reports, with **0** external Gemini requests executed.
- **Classification:** The reported `gemini-4-hydrogen-medium` HTTP 503 capacity error originated from **Antigravity IDE assistant model-serving infrastructure**, not from `InterviewForge_Backend`.

## 5. Deferred Disclosures

- Phase 5.9 live RAG generation verification remains deferred (`docs/phase_5_deferred_live_verification.md`; `production_readiness = false`).
- Mocked offline extraction tests validate schema, grounding, and security contracts rather than live LLM extraction accuracy.
- Least-privilege `NOBYPASSRLS` role and principal-bound authentication remain pending before production deployment.
