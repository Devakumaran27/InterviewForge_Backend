"""Offline unit tests for Phase 6.3 CompetencyExtractor."""

from __future__ import annotations

import asyncio

import pytest

from app.ai.core.competency_extractor import (
    CompetencyExtractionError,
    CompetencyExtractor,
)
from app.schemas.core_ai import (
    CompetencyExtractionRequest,
    JobDescriptionAnalysisResult,
)


def _sample_jd(**overrides: object) -> JobDescriptionAnalysisResult:
    base: dict[str, object] = {
        "role_title": "Generative AI Developer",
        "seniority": "easy",
        "required_skills": ["Python", "RAG", "FastAPI"],
        "preferred_skills": ["Docker", "PostgreSQL"],
        "responsibilities": ["Build RAG pipelines in Python with FastAPI."],
        "evidence_quotes": [
            "Experience with Python and RAG pipelines.",
            "Knowledge of FastAPI REST APIs.",
        ],
    }
    base.update(overrides)
    return JobDescriptionAnalysisResult.model_validate(base)


def test_required_preferred_weights_and_evidence_preservation() -> None:
    extractor = CompetencyExtractor()
    profile = extractor.extract(CompetencyExtractionRequest(jd_analysis=_sample_jd()))

    assert profile.job_title == "Generative AI Developer"
    assert profile.seniority == "easy"
    assert abs(profile.total_weight - 1.0) <= 1e-6
    assert abs(sum(c.weight for c in profile.competencies) - 1.0) <= 1e-6

    by_skill = {c.skill: c for c in profile.competencies}
    assert set(by_skill) == {"python", "rag", "fastapi", "docker", "sql"}
    assert by_skill["python"].priority == "required"
    assert by_skill["docker"].priority == "preferred"
    assert by_skill["python"].weight > by_skill["docker"].weight
    assert any("Python" in q for q in by_skill["python"].evidence)


def test_duplicate_normalization_and_required_overrides_preferred() -> None:
    jd = _sample_jd(
        required_skills=["Python", "Vector Database"],
        preferred_skills=["python", "RAG", "FastAPI"],
    )
    profile = CompetencyExtractor().extract(CompetencyExtractionRequest(jd_analysis=jd))
    skills = [c.skill for c in profile.competencies]
    assert skills == ["python", "rag", "fastapi"]
    by_skill = {c.skill: c for c in profile.competencies}
    assert by_skill["python"].priority == "required"
    assert by_skill["rag"].priority == "required"
    assert by_skill["fastapi"].priority == "preferred"


@pytest.mark.parametrize(
    ("seniority", "expected_diff", "expect_warning"),
    [
        ("easy", "easy", False),
        ("medium", "medium", False),
        ("hard", "hard", False),
        ("unknown", "easy", True),
    ],
)
def test_seniority_based_initial_difficulty(
    seniority: str, expected_diff: str, expect_warning: bool
) -> None:
    jd = _sample_jd(seniority=seniority)
    profile = CompetencyExtractor().extract(CompetencyExtractionRequest(jd_analysis=jd))
    assert all(c.initial_difficulty == expected_diff for c in profile.competencies)
    has_unknown_warn = any("unknown" in w.lower() for w in profile.coverage_warnings)
    assert has_unknown_warn is expect_warning


def test_unsupported_skills_reported_and_empty_profile_rejected() -> None:
    jd_partial = _sample_jd(
        required_skills=["Python", "RAG", "UnderwaterBasketWeaving"],
        preferred_skills=["FastAPI"],
    )
    profile = CompetencyExtractor().extract(CompetencyExtractionRequest(jd_analysis=jd_partial))
    assert "UnderwaterBasketWeaving" in profile.unsupported_skills
    assert all(c.knowledge_base_supported for c in profile.competencies)
    assert abs(profile.total_weight - 1.0) <= 1e-6

    jd_empty = _sample_jd(required_skills=["QuantumBasketWeaving"], preferred_skills=[])
    with pytest.raises(CompetencyExtractionError):
        CompetencyExtractor().extract(CompetencyExtractionRequest(jd_analysis=jd_empty))


def test_eight_round_coverage_warnings_and_runnable() -> None:
    jd_many = _sample_jd(
        required_skills=[
            "Python",
            "RAG",
            "LangChain",
            "FastAPI",
            "PostgreSQL",
            "Docker",
            "Java",
            "Algorithms",
            "System Design",
        ],
        preferred_skills=[],
    )
    runnable = CompetencyExtractor().as_runnable()
    profile = asyncio.run(
        runnable.ainvoke(CompetencyExtractionRequest(jd_analysis=jd_many, planned_rounds=8))
    )
    assert len(profile.competencies) == 9
    assert any("planned_rounds=8" in w for w in profile.coverage_warnings)
