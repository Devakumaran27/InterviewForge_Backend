"""Unit tests for CitationEvaluator regression cases."""

from __future__ import annotations

from app.ai.evaluation.citation_evaluator import CitationEvaluator
from app.ai.evaluation.grounding_evaluator import GroundingEvaluator
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationObservation,
    ExpectedEvidence,
)


def test_citation_evaluator_catches_fabricated_excluded_duplicate_and_irrelevant() -> None:
    ge = GroundingEvaluator()
    ce = CitationEvaluator()
    case = EvaluationCase(
        case_id="cit-1",
        category=EvaluationCaseType.CITATION_CORRECTNESS,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query="Explain FastAPI.",
        evidence_fixtures=(
            ExpectedEvidence(source_id="s1", alias="S1", title="FastAPI", content="FastAPI uses Pydantic validation."),
            ExpectedEvidence(source_id="s2", alias="S2", title="Java", content="Java runs on the JVM."),
        ),
    )
    obs = EvaluationObservation(
        case_id="cit-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        included_aliases=("S1", "S2"),
        excluded_aliases=("S3",),
        cited_aliases=("S9", "S3"),
        claims=(
            {"claim_id": "c1", "claim_text": "FastAPI uses Pydantic validation.", "supporting_source_ids": ["S2", "S2", "S9"]},
            {"claim_id": "c2", "claim_text": "Missing citation claim.", "supporting_source_ids": []},
        ),
    )
    grd = ge.evaluate(case, obs)
    res = ce.evaluate(case, obs, grd)
    assert res.structural_valid is False
    assert "S9" in res.fabricated_citations
    assert "S3" in res.excluded_citations
    assert res.duplicate_citations == 1
    assert "c2" in res.missing_citation_claim_ids
    assert res.citation_precision_proxy == 0.0
