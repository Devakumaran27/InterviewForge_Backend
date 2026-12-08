-- Migration 003: Indexes, Security Grants & Row-Level Security
-- Exact cosine-distance search is used initially for 130 chunks.
-- Optional future HNSW index for larger corpora:
--   CREATE INDEX IF NOT EXISTS idx_rag_embeddings_hnsw
--   ON interviewforge.rag_embeddings USING hnsw (embedding extensions.vector_cosine_ops);

-- Catalog indexes
CREATE INDEX IF NOT EXISTS idx_question_bank_domain_skill_diff
    ON interviewforge.question_bank (domain, skill, difficulty);
CREATE INDEX IF NOT EXISTS idx_question_bank_review_status
    ON interviewforge.question_bank (review_status);
CREATE INDEX IF NOT EXISTS idx_question_bank_role_tags_gin
    ON interviewforge.question_bank USING gin (role_tags);

CREATE INDEX IF NOT EXISTS idx_learning_resources_skill_diff
    ON interviewforge.learning_resources (skill, difficulty);

-- RAG documents & chunks indexes
CREATE INDEX IF NOT EXISTS idx_rag_documents_type_visibility
    ON interviewforge.rag_documents (document_type, visibility);
CREATE INDEX IF NOT EXISTS idx_rag_documents_question_id
    ON interviewforge.rag_documents (question_id);
CREATE INDEX IF NOT EXISTS idx_rag_documents_resource_id
    ON interviewforge.rag_documents (resource_id);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_document_id
    ON interviewforge.rag_chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_domain_skill_diff
    ON interviewforge.rag_chunks (domain, skill, difficulty);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_type_vis_rev
    ON interviewforge.rag_chunks (document_type, visibility, review_status);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_emb_text_hash
    ON interviewforge.rag_chunks (embedding_text_hash);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_role_tags_gin
    ON interviewforge.rag_chunks USING gin (role_tags);

-- Vector embeddings & audit indexes
CREATE INDEX IF NOT EXISTS idx_rag_embeddings_chunk_id
    ON interviewforge.rag_embeddings (chunk_id);
CREATE INDEX IF NOT EXISTS idx_rag_embeddings_model_config
    ON interviewforge.rag_embeddings (embedding_provider, embedding_model, embedding_dimensions, embedding_config_hash);
CREATE INDEX IF NOT EXISTS idx_rag_embeddings_text_hash
    ON interviewforge.rag_embeddings (embedding_text_hash);
CREATE INDEX IF NOT EXISTS idx_ingestion_runs_status
    ON interviewforge.ingestion_runs (execution_status, started_at DESC);

-- Schema & table privilege hardening (private schema hidden from Supabase PostgREST/GraphQL)
REVOKE ALL ON SCHEMA interviewforge FROM PUBLIC, anon, authenticated;
REVOKE ALL ON ALL TABLES IN SCHEMA interviewforge FROM PUBLIC, anon, authenticated;

-- Enable Row-Level Security (RLS) on all tables; note postgres/service_role have BYPASSRLS
ALTER TABLE interviewforge.schema_migrations ENABLE ROW LEVEL SECURITY;
ALTER TABLE interviewforge.job_descriptions ENABLE ROW LEVEL SECURITY;
ALTER TABLE interviewforge.question_bank ENABLE ROW LEVEL SECURITY;
ALTER TABLE interviewforge.evaluation_rubrics ENABLE ROW LEVEL SECURITY;
ALTER TABLE interviewforge.learning_resources ENABLE ROW LEVEL SECURITY;
ALTER TABLE interviewforge.rag_documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE interviewforge.rag_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE interviewforge.rag_embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE interviewforge.ingestion_runs ENABLE ROW LEVEL SECURITY;

-- Explicit deny-all policies for anon and authenticated roles
DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'schema_migrations',
        'job_descriptions',
        'question_bank',
        'evaluation_rubrics',
        'learning_resources',
        'rag_documents',
        'rag_chunks',
        'rag_embeddings',
        'ingestion_runs'
    ]
    LOOP
        EXECUTE format('DROP POLICY IF EXISTS deny_anon_all ON interviewforge.%I', tbl);
        EXECUTE format('CREATE POLICY deny_anon_all ON interviewforge.%I FOR ALL TO anon USING (false) WITH CHECK (false)', tbl);
        EXECUTE format('DROP POLICY IF EXISTS deny_authenticated_all ON interviewforge.%I', tbl);
        EXECUTE format('CREATE POLICY deny_authenticated_all ON interviewforge.%I FOR ALL TO authenticated USING (false) WITH CHECK (false)', tbl);
    END LOOP;
END $$;
