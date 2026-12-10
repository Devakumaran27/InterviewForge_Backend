# Phase 6 Handoff – Core Interview & Assessment Engine

## Reusable Phase 5 Interfaces & Services

- **LLM Infrastructure:** `LLMService` (`app/services/llm_service.py`), `BaseLLMProvider` (`app/ai/llm/base.py`), `GeminiLLMProvider` (`app/ai/llm/providers/gemini.py`), `StructuredOutputParser` (`app/ai/llm/structured_output.py`), `GenerationQuotaManager`, `TokenBudgetManager`, `RetryManager`.
- **Prompt Management:** `PromptRegistry`, `PromptRenderer`, `PromptValidator` (`app/ai/prompts/`), versioned templates (`v1.1.0`).
- **RAG & Retrieval:** `RetrievalService` (`app/services/retrieval_service.py`), `RAGGenerationService` (`app/services/rag_generation_service.py`), `read_only_transaction` (`app/database/connection.py`).
- **Security & Evaluation:** `InputValidator`, `ContextScanner`, `OutputValidator` (`app/ai/security/`), `LLMEvaluationService` (`app/services/llm_evaluation_service.py`).
- **Database Tables (Schema `interviewforge`, Migrations `001`–`003`):** `job_descriptions` (10), `question_bank` (100), `evaluation_rubrics` (100), `learning_resources` (30), `rag_documents` (130), `rag_chunks` (130), `rag_embeddings` (130), `ingestion_runs`, `schema_migrations`.

## Known Limitations & Blockers Before Production

1. **Deferred Live RAG Verification:** Live structured generation, semantic grounding, citation quality, and assessment scoring remain `not_evaluated` live (`docs/phase_5_deferred_live_verification.md`).
2. **Database Least-Privilege Role:** Current `postgres` role has `BYPASSRLS=true`; Phase 6/production requires a `NOBYPASSRLS` application role.
3. **Principal-Bound Auth:** Authentication, session ownership authorization, and production rate limiting are not yet implemented.
4. **Human Review:** Synthetic retrieval/grounding benchmarks, questions, and rubrics await human review.

## Recommended Phase 6 Sequence

1. Design session state persistence & interview domain schemas (new migrations building on `001`–`003`).
2. Implement adaptive question selection, answer evaluation (reusing `RAGGenerationService` internal assessment separation), and follow-up decision logic.
3. Add principal-bound auth, `NOBYPASSRLS` database role, and FastAPI interview session endpoints.
4. Validate end-to-end with mocked tests first, then controlled live verification when authorized.
