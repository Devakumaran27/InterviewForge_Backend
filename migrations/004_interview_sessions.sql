-- Migration 004: Persistent Interview Sessions and Turns
-- Additive tables inside the private interviewforge schema.

CREATE TABLE IF NOT EXISTS interviewforge.interviews (
    interview_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL UNIQUE,
    job_description TEXT NOT NULL CHECK (char_length(trim(job_description)) > 0),
    target_role TEXT,
    seniority TEXT NOT NULL CHECK (char_length(trim(seniority)) > 0),
    interview_status TEXT NOT NULL CHECK (
        interview_status IN ('created', 'in_progress', 'completed', 'incomplete', 'failed', 'questions_exhausted')
    ),
    planned_rounds INTEGER NOT NULL CHECK (planned_rounds >= 8),
    completed_scored_rounds INTEGER NOT NULL DEFAULT 0 CHECK (completed_scored_rounds >= 0),
    current_competency_id TEXT,
    current_difficulty TEXT CHECK (current_difficulty IS NULL OR current_difficulty IN ('easy', 'medium', 'hard')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS interviewforge.interview_turns (
    turn_id UUID PRIMARY KEY,
    interview_id TEXT NOT NULL REFERENCES interviewforge.interviews(interview_id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    submission_id TEXT NOT NULL,
    round_number INTEGER NOT NULL CHECK (round_number >= 1),
    attempt_number INTEGER NOT NULL DEFAULT 1 CHECK (attempt_number >= 1),
    candidate_answer TEXT NOT NULL,
    answer_input_mode TEXT NOT NULL CHECK (
        answer_input_mode IN ('text', 'voice_transcript', 'voice_to_voice')
    ),
    difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'medium', 'hard')),
    evaluation_score NUMERIC(5,2) CHECK (
        evaluation_score IS NULL OR (evaluation_score >= 0 AND evaluation_score <= 100)
    ),
    adaptive_decision TEXT NOT NULL,
    candidate_safe_explanation TEXT NOT NULL,
    consumed_scored_round BOOLEAN NOT NULL DEFAULT FALSE,
    is_off_topic BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_interview_turns_submission UNIQUE (interview_id, submission_id)
);

-- Prevent duplicate scored turns for the same round while allowing multiple off-topic attempts.
CREATE UNIQUE INDEX IF NOT EXISTS uq_interview_turns_scored_round
    ON interviewforge.interview_turns (interview_id, round_number)
    WHERE consumed_scored_round = TRUE;
