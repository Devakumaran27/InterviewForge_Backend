-- Migration 002: RAG Documents, Chunks, 768-dim pgvector Embeddings & Ingestion Audit
-- Requires pgvector extension installed in 'extensions' schema (verified 0.8.2).
-- Note: Supporting a different vector dimension in the future requires a separate migration/table.

CREATE TABLE IF NOT EXISTS interviewforge.rag_documents (
    document_id TEXT PRIMARY KEY,
    document_type TEXT NOT NULL CHECK (document_type IN ('question_document', 'resource_document')),
    source_record_id TEXT NOT NULL,
    question_id TEXT REFERENCES interviewforge.question_bank(question_id) ON DELETE CASCADE,
    resource_id TEXT REFERENCES interviewforge.learning_resources(resource_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    domain TEXT NOT NULL,
    skill TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'medium', 'hard')),
    role_tags JSONB NOT NULL,
    source_metadata JSONB NOT NULL,
    review_status TEXT NOT NULL CHECK (review_status IN ('verified_open_source', 'requires_human_review', 'reviewed')),
    visibility TEXT NOT NULL CHECK (visibility IN ('internal_assessment_only', 'candidate_safe')),
    contains_reference_answer BOOLEAN NOT NULL,
    content_hash CHAR(64) NOT NULL UNIQUE,
    schema_version TEXT NOT NULL DEFAULT '1.0.0',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_rag_doc_source_ref CHECK (
        (document_type = 'question_document' AND question_id IS NOT NULL AND resource_id IS NULL AND question_id = source_record_id)
        OR
        (document_type = 'resource_document' AND resource_id IS NOT NULL AND question_id IS NULL AND resource_id = source_record_id)
    ),
    CONSTRAINT chk_rag_doc_visibility_safety CHECK (
        NOT (document_type = 'question_document' AND contains_reference_answer = TRUE AND visibility = 'candidate_safe')
    )
);

CREATE TABLE IF NOT EXISTS interviewforge.rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES interviewforge.rag_documents(document_id) ON DELETE CASCADE,
    source_record_id TEXT NOT NULL,
    document_type TEXT NOT NULL CHECK (document_type IN ('question_document', 'resource_document')),
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    total_chunks INTEGER NOT NULL CHECK (total_chunks >= 1 AND chunk_index < total_chunks),
    content TEXT NOT NULL,
    embedding_text TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK (token_count >= 1),
    token_count_method TEXT NOT NULL,
    char_start INTEGER NOT NULL CHECK (char_start >= 0),
    char_end INTEGER NOT NULL CHECK (char_end > char_start),
    injected_context_prefix TEXT NOT NULL DEFAULT '',
    domain TEXT NOT NULL,
    skill TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'medium', 'hard')),
    role_tags JSONB NOT NULL,
    source_metadata JSONB NOT NULL,
    review_status TEXT NOT NULL CHECK (review_status IN ('verified_open_source', 'requires_human_review', 'reviewed')),
    visibility TEXT NOT NULL CHECK (visibility IN ('internal_assessment_only', 'candidate_safe')),
    contains_reference_answer BOOLEAN NOT NULL,
    content_hash CHAR(64) NOT NULL,
    embedding_text_hash CHAR(64) NOT NULL,
    parent_document_hash CHAR(64) NOT NULL,
    chunking_strategy TEXT NOT NULL CHECK (chunking_strategy IN ('atomic_record', 'structure_aware_fallback')),
    schema_version TEXT NOT NULL DEFAULT '1.0.0',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_rag_chunks_doc_index UNIQUE (document_id, chunk_index),
    CONSTRAINT chk_rag_chunk_visibility_safety CHECK (
        NOT (document_type = 'question_document' AND contains_reference_answer = TRUE AND visibility = 'candidate_safe')
    )
);

CREATE TABLE IF NOT EXISTS interviewforge.rag_embeddings (
    embedding_id UUID PRIMARY KEY DEFAULT extensions.gen_random_uuid(),
    chunk_id TEXT NOT NULL REFERENCES interviewforge.rag_chunks(chunk_id) ON DELETE CASCADE,
    embedding_provider TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dimensions INTEGER NOT NULL CHECK (embedding_dimensions = 768),
    task_type TEXT NOT NULL CHECK (task_type IN ('RETRIEVAL_DOCUMENT', 'RETRIEVAL_QUERY')),
    normalization_strategy TEXT NOT NULL DEFAULT 'l2_unit_norm',
    embedding_text_hash CHAR(64) NOT NULL,
    embedding_config_hash CHAR(64) NOT NULL,
    embedding extensions.vector(768) NOT NULL,
    schema_version TEXT NOT NULL DEFAULT '1.0.0',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_rag_embeddings_chunk_config UNIQUE (chunk_id, embedding_config_hash)
);

CREATE TABLE IF NOT EXISTS interviewforge.ingestion_runs (
    ingestion_run_id UUID PRIMARY KEY DEFAULT extensions.gen_random_uuid(),
    dataset_fingerprint CHAR(64) NOT NULL,
    embedding_provider TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dimensions INTEGER NOT NULL CHECK (embedding_dimensions > 0),
    execution_status TEXT NOT NULL CHECK (execution_status IN ('pending', 'running', 'completed', 'partially_completed', 'failed')),
    expected_record_count INTEGER NOT NULL CHECK (expected_record_count >= 0),
    successful_record_count INTEGER NOT NULL DEFAULT 0 CHECK (successful_record_count >= 0),
    failed_record_count INTEGER NOT NULL DEFAULT 0 CHECK (failed_record_count >= 0),
    skipped_record_count INTEGER NOT NULL DEFAULT 0 CHECK (skipped_record_count >= 0),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    sanitized_error_metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);
