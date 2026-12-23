-- Migration 008: Multi-User Ownership, User Accounts, and Single-Use Invitations
-- Additive tables inside the private interviewforge schema.
-- Do NOT backfill or modify historical interviewforge.interviews records.

CREATE TABLE IF NOT EXISTS interviewforge.user_accounts (
    user_id UUID PRIMARY KEY,
    email TEXT NOT NULL CHECK (char_length(trim(email)) > 0),
    role TEXT NOT NULL DEFAULT 'candidate' CHECK (role IN ('candidate', 'hiring_manager')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS interviewforge.interview_ownership (
    interview_id TEXT PRIMARY KEY REFERENCES interviewforge.interviews(interview_id) ON DELETE CASCADE,
    candidate_user_id UUID NULL REFERENCES interviewforge.user_accounts(user_id) ON DELETE SET NULL,
    hiring_manager_user_id UUID NOT NULL REFERENCES interviewforge.user_accounts(user_id) ON DELETE RESTRICT,
    assigned_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS interviewforge.interview_invitations (
    invitation_id UUID PRIMARY KEY,
    interview_id TEXT NOT NULL REFERENCES interviewforge.interviews(interview_id) ON DELETE CASCADE,
    invite_hash TEXT NOT NULL UNIQUE CHECK (char_length(trim(invite_hash)) = 64),
    intended_email TEXT NOT NULL CHECK (char_length(trim(intended_email)) > 0),
    expires_at TIMESTAMPTZ NOT NULL,
    accepted_by_user_id UUID NULL REFERENCES interviewforge.user_accounts(user_id) ON DELETE SET NULL,
    accepted_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_interview_ownership_candidate
    ON interviewforge.interview_ownership (candidate_user_id)
    WHERE candidate_user_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_interview_ownership_manager
    ON interviewforge.interview_ownership (hiring_manager_user_id);

CREATE INDEX IF NOT EXISTS idx_interview_invitations_interview_created
    ON interviewforge.interview_invitations (interview_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_interview_invitations_email_expires
    ON interviewforge.interview_invitations (lower(intended_email), expires_at);

REVOKE ALL ON TABLE interviewforge.user_accounts FROM PUBLIC, anon, authenticated;
REVOKE ALL ON TABLE interviewforge.interview_ownership FROM PUBLIC, anon, authenticated;
REVOKE ALL ON TABLE interviewforge.interview_invitations FROM PUBLIC, anon, authenticated;

DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'user_accounts',
        'interview_ownership',
        'interview_invitations'
    ]
    LOOP
        EXECUTE format('ALTER TABLE interviewforge.%I ENABLE ROW LEVEL SECURITY', tbl);
        EXECUTE format('DROP POLICY IF EXISTS deny_anon_all ON interviewforge.%I', tbl);
        EXECUTE format('CREATE POLICY deny_anon_all ON interviewforge.%I FOR ALL TO anon USING (false) WITH CHECK (false)', tbl);
        EXECUTE format('DROP POLICY IF EXISTS deny_authenticated_all ON interviewforge.%I', tbl);
        EXECUTE format('CREATE POLICY deny_authenticated_all ON interviewforge.%I FOR ALL TO authenticated USING (false) WITH CHECK (false)', tbl);
    END LOOP;
END $$;
