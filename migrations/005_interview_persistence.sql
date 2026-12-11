-- Migration 005: Competency Scores, Assessment Reports, and Idempotent Submissions

CREATE TABLE IF NOT EXISTS interviewforge.competency_scores (
    interview_id TEXT NOT NULL REFERENCES interviewforge.interviews(interview_id) ON DELETE CASCADE,
    competency_id TEXT NOT NULL,
    skill TEXT NOT NULL,
    rounds_assessed INTEGER NOT NULL DEFAULT 0 CHECK (rounds_assessed >= 0),
    aggregated_score NUMERIC(5,2) NOT NULL DEFAULT 0 CHECK (
        aggregated_score >= 0 AND aggregated_score <= 100
    ),
    assessment_evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (interview_id, competency_id)
);

CREATE TABLE IF NOT EXISTS interviewforge.assessment_reports (
    report_id UUID PRIMARY KEY,
    interview_id TEXT NOT NULL UNIQUE REFERENCES interviewforge.interviews(interview_id) ON DELETE CASCADE,
    overall_score NUMERIC(5,2) NOT NULL CHECK (overall_score >= 0 AND overall_score <= 100),
    competency_breakdown JSONB NOT NULL DEFAULT '[]'::jsonb,
    strengths JSONB NOT NULL DEFAULT '[]'::jsonb,
    knowledge_gaps JSONB NOT NULL DEFAULT '[]'::jsonb,
    recommended_resources JSONB NOT NULL DEFAULT '[]'::jsonb,
    completion_status TEXT NOT NULL,
    structured_payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS interviewforge.interview_submissions (
    submission_id TEXT NOT NULL,
    interview_id TEXT NOT NULL REFERENCES interviewforge.interviews(interview_id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    payload_fingerprint TEXT NOT NULL,
    processing_status TEXT NOT NULL CHECK (processing_status IN ('pending', 'completed', 'failed')),
    candidate_safe_result JSONB,
    recovery_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (interview_id, submission_id)
);
