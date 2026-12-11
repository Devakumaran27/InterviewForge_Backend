-- Migration 006: Indexes, Privilege Hardening, and Row-Level Security for Persistent Interview Memory

CREATE INDEX IF NOT EXISTS idx_interviews_status_updated
    ON interviewforge.interviews (interview_status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_interview_turns_interview_created
    ON interviewforge.interview_turns (interview_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_interview_turns_question_id
    ON interviewforge.interview_turns (interview_id, question_id);
CREATE INDEX IF NOT EXISTS idx_competency_scores_interview
    ON interviewforge.competency_scores (interview_id);
CREATE INDEX IF NOT EXISTS idx_interview_submissions_status
    ON interviewforge.interview_submissions (interview_id, processing_status, updated_at DESC);

-- Harden schema and table privileges (private schema hidden from PostgREST/GraphQL)
REVOKE ALL ON SCHEMA interviewforge FROM PUBLIC, anon, authenticated;
REVOKE ALL ON ALL TABLES IN SCHEMA interviewforge FROM PUBLIC, anon, authenticated;

-- Enable RLS and explicit deny-all policies for anon and authenticated on new application tables
-- Note: postgres/service_role bypass RLS; least-privilege runtime role + principal-bound auth required for public prod.
DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'interviews',
        'interview_turns',
        'competency_scores',
        'assessment_reports',
        'interview_submissions',
        'checkpoint_migrations',
        'checkpoints',
        'checkpoint_blobs',
        'checkpoint_writes'
    ]
    LOOP
        IF to_regclass(format('interviewforge.%I', tbl)) IS NOT NULL THEN
            EXECUTE format('ALTER TABLE interviewforge.%I ENABLE ROW LEVEL SECURITY', tbl);
            EXECUTE format('DROP POLICY IF EXISTS deny_anon_all ON interviewforge.%I', tbl);
            EXECUTE format('CREATE POLICY deny_anon_all ON interviewforge.%I FOR ALL TO anon USING (false) WITH CHECK (false)', tbl);
            EXECUTE format('DROP POLICY IF EXISTS deny_authenticated_all ON interviewforge.%I', tbl);
            EXECUTE format('CREATE POLICY deny_authenticated_all ON interviewforge.%I FOR ALL TO authenticated USING (false) WITH CHECK (false)', tbl);
        END IF;
    END LOOP;
END $$;
