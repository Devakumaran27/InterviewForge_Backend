# Phase 5 LLM & RAG Generation Architecture

## Implemented Components vs. Planned Components

- **Implemented (Phase 5.1–5.10):** Provider abstraction (`BaseLLMProvider`, `LLMProviderFactory`), async `GeminiLLMProvider` (`gemini-3.5-flash-lite`), `LLMService`, `GeminiSchemaAdapter` & `StructuredOutputParser`, `PromptRegistry` / `PromptRenderer` / `PromptValidator`, `TokenBudgetManager` / `GenerationQuotaManager` / `RetryManager` / `UsageLedger` / `PersistedCombinedRequestBudget` / `PersistedConsumedAuthorizationRegistry`, `RAGGenerationService` (`RAGAccessPolicy`, `CandidateSafeContextProjector`, `SourceAliasRegistry`, `GroundingValidator`), `app/ai/security/` (input, context, output validators), `app/ai/evaluation/` (offline evaluation suite), and `read_only_transaction` (`transaction_read_only=on`).
- **Planned (Not Yet Implemented):** LangGraph orchestration, LangChain adapters, FastMCP tool servers, ReportLab PDF generation, n8n workflows, and the separate Streamlit frontend (`InterviewForge_Frontend`).

## Implemented RAG-Grounded Generation Pipeline

```mermaid
flowchart LR
    In["Validated Request"] --> SecIn["Input Security (InputValidator / InjectionDetector)"]
    SecIn --> Emb["Embedding (gemini-embedding-001, 768d)"]
    Emb --> DB["Supabase pgvector Retrieval (read_only_transaction=on)"]
    DB --> Pol["RAGAccessPolicy & CandidateSafeContextProjector"]
    Pol --> SecCtx["ContextScanner (Indirect Injection)"]
    SecCtx --> Alias["SourceAliasRegistry & PromptRenderer (v1.1.0)"]
    Alias --> Budget["TokenBudgetManager & PersistedCombinedRequestBudget"]
    Budget --> LLM["GeminiLLMProvider (gemini-3.5-flash-lite)"]
    LLM --> Parse["StructuredOutputParser & GroundingValidator"]
    Parse --> SecOut["OutputValidator (Canary / Secret / URL Check)"]
    SecOut --> Eval["Offline Evaluation Framework"]
```

## Security & Database Boundaries

- Candidate-safe contexts exclude reference answers, internal rubrics, and private metadata.
- Local PostgreSQL connections currently use the `postgres` role (`BYPASSRLS=true`). Production deployment remains blocked until a least-privilege `NOBYPASSRLS` role and principal-bound authentication/authorization are implemented.
