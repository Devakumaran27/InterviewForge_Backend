# InterviewForge AI — Dataset Documentation

## Purpose

The `data/` directory stores technical interview datasets used by InterviewForge AI for **knowledge retrieval (RAG)**, **rubric-based evaluation**, and **agentic workflow testing** — **not** for LLM training or fine-tuning.

---

## Raw vs. Processed Separation

- **`data/raw/`**: Unmodified, original source files downloaded directly from verified open-source repositories. Never edit files in `data/raw/` in place.
- **`data/processed/`**: Normalized, deduplicated, schema-validated JSON datasets (`open_source_questions.json`, `mvp_questions.json`, `mvp_rubrics.json`, `mvp_job_descriptions.json`, `mvp_learning_resources.json`, `quality_audit_report.json`, `validation_report.json`).
- **`evaluation/`**: Ground-truth evaluation test cases (`mvp_evaluation_tests.json`) kept strictly separate from retrieval documents.
- **`scripts/`**: Repeatable CLI scripts (`prepare_dataset.py`, `validate_dataset.py`).

---

## Dataset Schemas & Centralized Taxonomy (`app/schemas/`)

- **`taxonomy.py`:** Centralized `SUPPORTED_DOMAINS`, `SUPPORTED_ROLES`, and Unicode NFKC + `snake_case` normalization (`normalize_identifier`, `normalize_skill`) shared across questions, job descriptions, and learning resources.
- **`QuestionRecord` (`question.py`):** `question_id`, `domain`, `skill`, `role_tags`, `difficulty` (`easy`/`medium`/`hard`), `question_type`, `question_text`, `reference_answer`, `expected_concepts`, `follow_up_hints`, `source` (`SourceMetadata` with `license`, `attribution`, `review_status`, `content_hash`).
- **`RubricRecord` (`rubric.py`):** `rubric_id`, `question_id`, `criteria` (`concept`, `max_score`, `scoring_guidance`, `partial_credit_rules`), `maximum_score` (`100`), `requires_human_review`. Criteria must be non-overlapping and sum to `100`.
- **`JobDescriptionRecord` (`job_description.py`):** `job_id`, `job_title`, `seniority` (`junior`/`mid`/`senior`), `description`, `required_skills`.
- **`EvaluationTestRecord` (`evaluation.py`):** `test_id`, `question_id`, `test_category`, `candidate_answer`, `expected_score_range`, `acceptable_routes`, `is_off_topic`. Enforces adaptive routing consistency (`80–100 -> increase_difficulty/advance_competency`, `50–79 -> probe_deeper`, `<50 -> simplify_fundamentals`, `off_topic -> redirect_off_topic`).
- **`LearningResourceRecord` (`resource.py`):** `resource_id`, `skill`, `difficulty`, `title`, `url`, `resource_type`, `cost` (`free`).

---

## Current Dataset Counts (Phase 3.3)

- **Open-Source Normalized Pool (`open_source_questions.json`):** `440` valid questions (`442` raw parsed records: `110` CodePrep, `103` 30 Seconds, `11` DS Technical, `166` DS Theory, `52` Awesome GenAI; `2` exact duplicates removed; `0` quarantined).
- **Curated Dataset (`mvp_*.json` & `evaluation/mvp_evaluation_tests.json`):**
  - `100` technical interview questions (`80` clean open-source + `20` documentation-grounded gap questions)
  - Difficulty distribution: `40` easy (`40%`), `40` medium (`40%`), `20` hard (`20%`)
  - `100` linked evaluation rubrics (all flagged `requires_human_review: true`)
  - `10` synthetic job descriptions across all 5 roles
  - `50` evaluation test cases (`fully_correct`, `semantically_equivalent`, `partially_correct`, `mixed_correct_incorrect`, `incorrect`, `off_topic`, `prompt_injection`)
  - `30` free official learning resources

---

## Quality Audit & Human Review Requirements

- **Quality Audit & Human Review Report:** `data/processed/quality_audit_report.json` distinguishes structural schema validity from technical correctness; `data/processed/human_review_report.md` provides a readable review dossier for all `100` questions, `100` rubrics, and `50` evaluation tests.
- **Reproducibility & Git Tracking:** All files in `data/processed/` and `evaluation/` are deterministically reproducible via `scripts/prepare_dataset.py`. Both raw open-source datasets (all `MIT` / `CC-BY-4.0`) and curated processed/evaluation JSONs + reports are safe to track in Git; `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, and `*.log` remain excluded via `.gitignore`.
- **Human Review Status:** All `20` newly authored questions, all community-sourced `ds_technical`/`ds_theory`/`awesome_genai` items with extracted concepts, and all `100` rubrics retain `requires_human_review: true` until manually approved.

---

## CLI Execution Commands

```powershell
# Prepare processed datasets, quality audit, curated bundle, and validation reports
.\.venv\Scripts\python.exe scripts/prepare_dataset.py

# Re-run validation on curated datasets
.\.venv\Scripts\python.exe scripts/validate_dataset.py

# Run dataset test suite
.\.venv\Scripts\python.exe -m pytest tests/test_dataset.py -v
```

---

## RAG Document Generation & Chunking (Phase 4.1–4.2)

- **Why Record-Aware Atomic Chunking:** Each interview question or learning resource is a self-contained semantic unit. Preserving an entire question or resource as a single `atomic_record` chunk (when `<= soft_max_chunk_tokens`) avoids splitting questions away from their concepts/context.
- **Atomic vs. Fallback Chunking:** Provisional heuristic limits are `target_chunk_tokens=512`, `soft_max_chunk_tokens=1024`, `atomic_chunk_overlap=0`, and `fallback_overlap_tokens=64`. Oversized documents (`> 1024` estimated tokens) fall back to structure-aware splitting at Markdown headings/paragraphs without breaking fenced code blocks, storing any injected context prefix separately from `char_start`/`char_end` offsets.
- **Token Estimation Limitations:** `TokenCounter` (`heuristic_subword_bpe_regex_v1`, `is_exact_api_count=False`) is an offline heuristic estimator; exact provider-specific token counts will be verified in Phase 4.3.
- **Full `content` vs. `embedding_text`:** `content` holds the full structured record (including internal reference answers), whereas `embedding_text` embeds only retrieval-relevant signals (question prompt, domain, skill, difficulty, expected concepts, follow-up hints; or resource title, skill, difficulty, description without raw URLs).
- **Visibility & Human Review:** All `100` question chunks are `internal_assessment_only` (`contains_reference_answer=true`) and never `candidate_safe`; all `30` resource chunks are `candidate_safe`. All `review_status` flags are preserved.
- **Actual Chunk Statistics:** `130` input documents → `130` atomic chunks (`100` question + `30` resource), `0` split, `0` oversized, `content` tokens `min=130 / max=970 / avg=427.35`, `embedding_text` tokens `min=46 / max=154 / avg=85.59`.

### RAG CLI Commands

```powershell
.\.venv\Scripts\python.exe scripts/generate_documents.py
.\.venv\Scripts\python.exe scripts/generate_chunks.py
.\.venv\Scripts\python.exe scripts/test_embedding_service.py          # Offline mocked smoke test
.\.venv\Scripts\python.exe scripts/test_embedding_service.py --live   # Live Gemini API smoke test (requires approval & GEMINI_API_KEY)
.\.venv\Scripts\python.exe scripts/test_batch_processor.py            # Offline mocked 130-chunk batch smoke test
.\.venv\Scripts\python.exe scripts/test_batch_processor.py --live     # Controlled 8-input live batch test (requires approval)
.\.venv\Scripts\python.exe scripts/test_quota_checkpoint.py           # Offline crash-recovery & quota smoke test
.\.venv\Scripts\python.exe scripts/apply_migrations.py                # Dry-run migration inspection
.\.venv\Scripts\python.exe scripts/verify_database_schema.py          # Verify deployed Supabase schema
.\.venv\Scripts\python.exe scripts/ingest_dataset.py --dry-run        # Plan & fingerprint only (default)
.\.venv\Scripts\python.exe scripts/ingest_dataset.py --offline        # Offline mocked E2E ingestion simulation
.\.venv\Scripts\python.exe scripts/ingest_dataset.py --live           # Live Gemini + Supabase ingestion (requires approval)
.\.venv\Scripts\python.exe scripts/verify_ingestion.py                # Read-only DB ingestion verification
.\.venv\Scripts\python.exe scripts/test_retrieval.py                   # Offline mocked 12-scenario retrieval simulation
.\.venv\Scripts\python.exe scripts/test_retrieval.py --live --max-requests 5  # Controlled 5-query live verification
.\.venv\Scripts\python.exe scripts/evaluate_retrieval.py --offline         # Offline 30-query benchmark evaluation
.\.venv\Scripts\python.exe scripts/evaluate_retrieval.py --live --split dev --max-requests 20
.\.venv\Scripts\python.exe scripts/evaluate_retrieval.py --live --split held_out --max-requests 10
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Retrieval Quality Evaluation & Threshold Calibration (Phase 4.9)

- **Benchmark (`evaluation/retrieval_benchmark.json`, `evaluation/retrieval_benchmark_review.md`):** `30` synthetic queries (`20` `dev` + `10` `held_out`) across `9` categories with graded relevance (`0/1/2`) and justifications, strictly separate from the `50` answer-scoring evaluation cases and never ingested into `rag_embeddings`. All labels are `provisional_requires_human_review`.
- **Metrics & Top-K (`app/ai/rag/evaluation/`):** Computes `Precision@K` (fixed-K and over-returned), `Recall@K`, `Max Achievable Recall@K`, `F1@K`, `MRR`, `Hit Rate@K`, `DCG@K`, `nDCG@K`, empty-result rate, abstention rates, filter compliance, duplicate rate, and leakage rate across `K = [1, 3, 5, 10]` using a single max-K retrieval per query.
- **Controlled Live Evaluation & Threshold Calibration (Exploratory, Provisional Labels):** Executed `20` dev + `10` held-out queries (`30` total external `gemini-embedding-001` `RETRIEVAL_QUERY` requests, `0` failures, `0` retries). On `dev` (`19` evaluable + `1` out-of-domain), `MRR@5=1.0`, `Recall@5=1.0`, `nDCG@5=1.0`, `correct_abstention_rate=1.0`, `filter_compliance=1.0`, `leakage=0.0`. Threshold sweep (`[None, 0.50..0.85]`) froze `selected_threshold=None` (`data/reports/retrieval_threshold_calibration_report.json`) because no threshold improved `dev` F1/nDCG over baseline while `>=0.65` reduced recall. Held-out evaluation (`9` evaluable + `1` OOD) achieved `MRR@5=1.0`, `Recall@5=0.9444`, `Recall@10=1.0`, `nDCG@5=0.9807`, `correct_abstention_rate=1.0`, `filter_compliance=1.0`, `leakage=0.0`.
- **Domain & Skill Normalization Findings:** `normalize_domain_filter` maps human-readable aliases (e.g., `"Generative AI"` -> `"generative_ai"`) while preserving unknown values (`kubernetes_ops`, `rust`). Note that `rag_chunks.skill` normalizes `ai_engineering` -> `generative_ai`, `databases_sql` -> `sql`, and `http_apis` -> `rest_apis`.
- **Architecture & Security Gate:** See [docs/rag_architecture.md](../docs/rag_architecture.md) for the end-to-end Mermaid diagram, least-privilege PostgreSQL role plan (`postgres` `BYPASSRLS` deployment blocker), proposed `Top-K=3` candidate-question optimization (`RETRIEVAL_TOP_K=5` and `RETRIEVAL_MIN_SIMILARITY=None` preserved), and future Phase 5+ prompt-injection defense requirements.
- **Reports:** Offline report in `data/reports/retrieval_evaluation_report.json`; live reports in `data/reports/retrieval_evaluation_dev_live_report.json`, `data/reports/retrieval_threshold_calibration_report.json`, `data/reports/retrieval_evaluation_held_out_live_report.json`, and `data/reports/retrieval_evaluation_live_report.json`; final audit report in `data/reports/rag_final_verification_report.json`.

---

## Semantic Retrieval Engine, Filtering & Context Construction (Phase 4.8)

- **Architecture:** `RetrievalQueryBuilder` (deterministic, PII/secret-redacted, no LLM) → `QueryEmbeddingCache` (mode-isolated LRU+TTL with single-flight concurrency coalescing) → `GeminiEmbeddingService.embed_query()` (`gemini-embedding-001`, `768` dims, `RETRIEVAL_QUERY`, L2-normalized, quota- & budget-enforced) → `VectorStore.search_similar_chunks()` (exact `pgvector` cosine distance `<=>`, `similarity = 1 - cosine_distance`, pre-Top-K allowlisted metadata filters including `jsonb_array_elements_text` for `role_tags`) → `SemanticRetriever` → `RetrievalContextBuilder` (`TokenCounter` heuristic budget enforcement with whole-record boundary preservation and explicit `included_count`, `dropped_count`, `is_empty`, `budget_exhaustion_reason`).
- **Visibility & Security Separation:** Server-controlled `retrieval_purpose` enforces `internal_assessment_only` (`question_bank` reference answers/concepts/hints) vs. `candidate_question` (prompt-only projection) vs. `candidate_resource` (`candidate_safe` learning resources only). Raw vectors, held-out `eval_*` records, and stale/mismatched embeddings are excluded at SQL level. Note: the current `postgres` role has `BYPASSRLS`; a least-privilege runtime role is planned before exposing public endpoints or MCP/LangGraph integration.
- **Offline & Controlled Live Verification (`data/reports/retrieval_report.json`, `data/reports/retrieval_live_report.json`):** Verified `12` offline scenarios and `5` live Gemini `RETRIEVAL_QUERY` queries (`5` external API calls, `10` cached filter/exclusion/budget re-queries with `0` extra API calls; mean query embedding latency `656.12` ms, mean pgvector search latency `657.80` ms). Similarity thresholds (`min_similarity`) and formal Recall@K/Precision@K/MRR evaluation belong to Phase 4.9.

---

## Curated & RAG Vector Ingestion Pipeline (Phase 4.7)

- **Execution Modes:** `scripts/ingest_dataset.py` supports `--dry-run` (default), `--offline` (mocked provider + isolated temp storage), `--live` (explicitly authorized), and `--verify`, plus `--resume` and `--max-requests`.
- **Dataset Fingerprinting:** `RAGIngestionPipeline.compute_dataset_fingerprint()` hashes all 8 input JSONs, schema versions, and `embedding_config_hash` (no timestamps) to detect modified inputs.
- **Transaction Boundaries & Idempotency:** External Gemini embeddings and durable local checkpoints finish *before* the single PostgreSQL transaction upserts `10` JDs → `100` questions → `100` rubrics → `30` resources → `130` documents → `130` chunks → `130` embeddings (`630` total knowledge records). Re-runs skip unchanged DB/cached embeddings; `ingestion_runs` tracks audit state independently.
- **Free-Tier Budget & Security:** Embedding `130` chunks requires `9` initial native batch requests (`11,127` est. tokens; `batch_size=16`, `max_concurrency=2`) — well within free-tier RPD/TPM (effective `RPM=8`, `TPM=8,000`, `RPD=80` with `20%` safety margin). Note: `postgres` currently has `BYPASSRLS`; a least-privilege runtime role is planned before public endpoints. Offline simulation report saved in `data/reports/ingestion_report.json`.
- **Controlled Live Ingestion & Verification (Verified):** Live ingestion (`--live --max-requests 15`) completed in `9` external `gemini-embedding-001` batch requests (`0` failures, `0` retries, `130` `768`-dim L2-normalized vectors), committed `630` knowledge records to `interviewforge` (`10` JDs, `100` questions, `100` rubrics, `30` resources, `130` documents, `130` chunks, `130` embeddings; `0` evaluation leaks), reconciled `db_ingested=true` checkpoints, and passed zero-request idempotency (`--live --max-requests 0` -> `0` external API calls) and read-only `verify_ingestion.py` checks (`data/reports/ingestion_live_report.json`, `data/reports/ingestion_verification_report.json`).

---

## Supabase PostgreSQL & pgvector Schema (Phase 4.6)

- **Private Schema (`interviewforge`):** Deployed to Supabase PostgreSQL `17.12` (`9` tables: `schema_migrations`, `job_descriptions`, `question_bank`, `evaluation_rubrics`, `learning_resources`, `rag_documents`, `rag_chunks`, `rag_embeddings`, `ingestion_runs`). Isolated from Supabase public REST/GraphQL schemas, with RLS enabled and `anon`/`authenticated` denied (`18` policies verified). Note: `postgres` runtime role has `BYPASSRLS`; a dedicated least-privilege runtime role should be provisioned before production launch.
- **Vector Storage (`rag_embeddings`):** Uses `extensions.vector(768)` (`pgvector 0.8.2`) with `UNIQUE (chunk_id, embedding_config_hash)` for model-aware identity and stale-embedding detection (`embedding_text_hash` comparison against `rag_chunks`). Exact cosine-distance search is used initially for `130` chunks (optional `hnsw` index documented in `003_indexes_and_security.sql`).
- **Migrations & Rollback:** `scripts/apply_migrations.py` runs in dry-run mode by default; `--apply` executes transactionally under `pg_advisory_lock` with SHA-256 checksum verification and rollback on failure. Schema & live verification reports are saved in `data/reports/database_schema_report.json` and `data/reports/database_live_verification_report.json`.

---

## Quota Management, Checkpointing & Crash Recovery (Phase 4.5)

- **Quota Architecture (`QuotaManager`):** Uses `asyncio.Lock` (released before sleeping), monotonic time for 60s sliding-window RPM/TPM, and UTC/Pacific (`America/Los_Angeles`) daily RPD persistence. Conservative application limits (`EMBEDDING_RPM_LIMIT=10`, `EMBEDDING_TPM_LIMIT=10000`, `EMBEDDING_RPD_LIMIT=100`, `EMBEDDING_QUOTA_SAFETY_MARGIN=0.20`, `EMBEDDING_MAX_QUOTA_WAIT_SECONDS=120`) protect free-tier budgets and are distinct from official provider limits or usage by other apps sharing the same project.
- **Checkpoint & Crash Recovery (`CheckpointManager`):** Tracks `pending`, `processing`, `completed`, `retryable_failed`, `permanently_failed`, and `deferred` states via atomic `.tmp` + `os.replace` writes and an exclusive `checkpoint.lock`. On restart, `processing` records reset to `pending`, corrupted checkpoints are backed up (`*.corrupted.*.bak`), and vectors are persisted to cache *before* marking `completed`.
- **Model-Aware Cache Identity:** Cache keys hash `(provider, model, dimensions, task_type, normalization_strategy, schema_version, embedding_text_hash)`. Incompatible or corrupted cache entries are rejected; non-embedding metadata updates reuse compatible vectors while refreshing `EmbeddingRecord` metadata.
- **Quarantine & Future Supabase Ingestion:** Permanently failed items are written to `data/embeddings/quarantine/`. Local checkpoints/caches (`data/embeddings/`) are gitignored and explicitly distinct (`db_ingested: false`) from future Phase 4.6 Supabase `pgvector` ingestion. Report saved in `data/reports/quota_checkpoint_report.json`.

---

## Batch Embedding Processing (Phase 4.4)

- **Native Multi-Input Batching:** `GeminiEmbeddingService.embed_documents()` sends `list[str]` to `client.aio.models.embed_content` (`RETRIEVAL_DOCUMENT`, `768` dims) rather than the separate file-based Batch API, reducing RPM while preserving exact input-to-output ordering. (Batching reduces request count, not total input token consumption.)
- **Configuration & Concurrency:** `EMBEDDING_BATCH_SIZE=16`, `EMBEDDING_MAX_CONCURRENCY=2` (enforced via `asyncio.Semaphore`), `EMBEDDING_MAX_RETRIES=3`, `EMBEDDING_INITIAL_RETRY_DELAY=2`, `EMBEDDING_MAX_RETRY_DELAY=30`.
- **Retry & Failure Classification:** Exponential backoff with jitter (respecting `Retry-After`) retries only transient `RateLimitError` / `TransientServerError`. `AuthenticationError`, `InvalidRequestError`, and `DailyQuotaExhaustedError` are never retried and trigger safe abort.
- **Deduplication:** Identical `embedding_text_hash` inputs are embedded once when model/dimensions/task match, while distinct `chunk_id`s and their metadata are preserved.
- **Future Integration (Phase 4.5):** Interfaces are structured for persistent checkpointing and free-tier quota tracking; report is saved in `data/reports/batch_processing_report.json` (labeled `offline_mocked` or `live`).

---

## Embedding Model Integration (Phase 4.3)

- **Provider & Model:** Google Gemini `gemini-embedding-001` via `google-genai==3.7.0` (`768` dimensions, `RETRIEVAL_DOCUMENT` for chunks, `RETRIEVAL_QUERY` for queries).
- **Free-Tier Limits & Privacy:** Free tier via Google AI Studio (no billing required; typical limits ~100 RPM / ~1,000 RPD / ~30,000 TPM; max `2,048` input tokens vs. max `154` estimated tokens in curated `embedding_text`). Because free-tier inputs may be reviewed by Google, only `chunk.embedding_text` is sent (never reference answers, rubrics, evaluation tests, candidate PII, DB credentials, or API keys).
- **Vector Normalization:** `gemini-embedding-001` requires manual L2 normalization when truncating to `768` dimensions; `l2_normalize()` is applied consistently to both document and query embeddings.
- **Configuration:** Set `GEMINI_API_KEY` in `.env` (optional at FastAPI startup; validated only when invoking the Gemini provider). Report saved in `data/reports/embedding_model_report.json`.
