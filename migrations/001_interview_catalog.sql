-- Migration 001: Private Application Schema, Migration Tracking & Structured Interview Catalog
-- Target: Supabase PostgreSQL 17.x (Free Tier)

CREATE SCHEMA IF NOT EXISTS interviewforge;

CREATE TABLE IF NOT EXISTS interviewforge.schema_migrations (
    version TEXT PRIMARY KEY,
    filename TEXT NOT NULL UNIQUE,
    checksum_sha256 CHAR(64) NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS interviewforge.job_descriptions (
    job_id TEXT PRIMARY KEY,
    job_title TEXT NOT NULL,
    seniority TEXT NOT NULL CHECK (seniority IN ('junior', 'mid', 'senior')),
    description TEXT NOT NULL,
    required_skills JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS interviewforge.question_bank (
    question_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    skill TEXT NOT NULL,
    role_tags JSONB NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'medium', 'hard')),
    question_type TEXT NOT NULL,
    question_text TEXT NOT NULL,
    reference_answer TEXT NOT NULL,
    expected_concepts JSONB NOT NULL DEFAULT '[]'::jsonb,
    follow_up_hints JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_metadata JSONB NOT NULL,
    content_hash CHAR(64) NOT NULL UNIQUE,
    review_status TEXT NOT NULL CHECK (review_status IN ('verified_open_source', 'requires_human_review', 'reviewed')),
    requires_human_review BOOLEAN NOT NULL DEFAULT TRUE,
    visibility TEXT NOT NULL DEFAULT 'internal_assessment_only' CHECK (visibility = 'internal_assessment_only'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS interviewforge.evaluation_rubrics (
    rubric_id TEXT PRIMARY KEY,
    question_id TEXT NOT NULL UNIQUE REFERENCES interviewforge.question_bank(question_id) ON DELETE CASCADE,
    criteria JSONB NOT NULL,
    maximum_score INTEGER NOT NULL DEFAULT 100 CHECK (maximum_score = 100),
    requires_human_review BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS interviewforge.learning_resources (
    resource_id TEXT PRIMARY KEY,
    skill TEXT NOT NULL,
    difficulty TEXT NOT NULL CHECK (difficulty IN ('easy', 'medium', 'hard')),
    title TEXT NOT NULL,
    url TEXT NOT NULL CHECK (url ~* '^https?://'),
    resource_type TEXT NOT NULL,
    cost TEXT NOT NULL DEFAULT 'free' CHECK (cost = 'free'),
    visibility TEXT NOT NULL DEFAULT 'candidate_safe' CHECK (visibility = 'candidate_safe'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
