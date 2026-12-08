# InterviewForge AI — RAG Architecture & Security Reference

## End-to-End Pipeline Architecture

```mermaid
flowchart TD
    A["Curated Datasets (data/processed/)"] --> B["DocumentGenerator (130 docs)"]
    B --> C["ChunkingPipeline (130 atomic chunks)"]
    C --> D["BatchProcessor + QuotaManager + CheckpointManager"]
    D -->|"gemini-embedding-001 (768d, RETRIEVAL_DOCUMENT, L2 norm)"| E["Supabase interviewforge (rag_embeddings + 6 catalog/RAG tables)"]
    F["RetrievalRequest"] --> G["RetrievalQueryBuilder (deterministic, PII-redacted)"]
    G --> H["QueryEmbeddingCache (mode-isolated LRU+TTL, single-flight)"]
    H -->|"Cache miss: embed_query (RETRIEVAL_QUERY)"| I["GeminiEmbeddingService"]
    H --> J["VectorStore.search_similar_chunks (exact pgvector <=>, pre-Top-K filters)"]
    E --> J
    J --> K["SemanticRetriever (server visibility + dedup + exclusion)"]
    K --> L["RetrievalContextBuilder (TokenCounter budget, boundary-preserved)"]
    M["RetrievalEvaluator & ThresholdCalibrator"] -->|"Offline / Controlled Live (30 queries)"| F
```

## Retrieval Configuration & Top-K Guidance
- **Runtime Defaults (`app/config.py`):** `RETRIEVAL_TOP_K=5`, `RETRIEVAL_MAX_TOP_K=20`, `RETRIEVAL_MIN_SIMILARITY=None`, `RETRIEVAL_CONTEXT_TOKEN_BUDGET=2048`, `RETRIEVAL_QUERY_CACHE_MAX_ENTRIES=256`, `RETRIEVAL_QUERY_CACHE_TTL_SECONDS=3600`, `RETRIEVAL_TIMEOUT_SECONDS=15.0`.
- **Proposed Future Optimization (`Top-K=3` for `candidate_question`):** In exploratory Phase 4.9 live evaluation (`K=1,3,5,10`), `K=3` achieved `Recall@3=1.0` (`dev`) / `0.9444` (`held_out`) with higher `F1@3` (`0.589` dev, `0.644` held-out) than `K=5` (`0.405` dev, `0.454` held-out). Default `RETRIEVAL_TOP_K=5` and `RETRIEVAL_MIN_SIMILARITY=None` are preserved without post-hoc tuning on held-out results; future callers can pass `RetrievalFilters(top_k=3)` per purpose.
- **Quota Clarification:** Application quota settings (`EMBEDDING_RPM_LIMIT=10`, `TPM=10000`, `RPD=100`, `safety_margin=0.20`) are conservative local guards and do not represent official provider quotas.

## Security, Least-Privilege DB Readiness & Prompt Injection Defenses
- **Deployment Security Gate (`BYPASSRLS`):** Current development connections use `postgres`, which holds `BYPASSRLS`. Before exposing public retrieval endpoints or MCP/LangGraph runtime flows:
  1. Provision a dedicated non-superuser runtime role (e.g. `interviewforge_app` with `NOBYPASSRLS`).
  2. Grant `USAGE` on `interviewforge` and `extensions`, `SELECT` on `job_descriptions`, `learning_resources`, `rag_documents`, `rag_chunks`, `rag_embeddings`, restricted internal access to `question_bank` / `evaluation_rubrics`, and `INSERT`/`UPDATE` only on future interview-session tables.
  3. Separate migration credentials (`postgres` / CI runner) from runtime credentials.
- **Candidate-Safe & Untrusted Content Rules:** Server-controlled `retrieval_purpose` (`internal_assessment`, `candidate_question`, `candidate_resource`) enforces visibility and excludes reference answers, rubrics, expected concepts, raw vectors, and `eval_*` cases. All retrieved text must be treated as untrusted data with strict delimiter isolation and prompt-injection defenses in future Phase 5+ LLM/MCP/LangGraph layers.
