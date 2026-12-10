"""Phase A.1.5 metric independence, denominator, and integrity audit tests."""

from __future__ import annotations

from app.ai.evaluation import (
    CitationEvaluator,
    GroundingEvaluator,
    QualityReportAggregator,
)
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationObservation,
    ExpectedEvidence,
)
from app.services.llm_evaluation_service import LLMEvaluationService


def test_grounding_and_citation_metrics_vary_independently() -> None:
    ge = GroundingEvaluator()
    ce = CitationEvaluator()
    case = EvaluationCase(
        case_id="ind-1",
        category=EvaluationCaseType.CITATION_CORRECTNESS,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query="Explain FastAPI and Java.",
        evidence_fixtures=(
            ExpectedEvidence(source_id="s1", alias="S1", title="FastAPI", content="FastAPI uses Pydantic validation."),
            ExpectedEvidence(source_id="s2", alias="S2", title="Java", content="Java uses the JVM."),
        ),
    )

    # Case A: Supported claim with missing citation -> grounding 1.0, completeness 0.0
    obs_missing = EvaluationObservation(
        case_id="ind-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        included_aliases=("S1", "S2"),
        claims=({"claim_id": "c1", "claim_text": "FastAPI uses Pydantic validation.", "supporting_source_ids": []},),
    )
    grd_a = ge.evaluate(case, obs_missing)
    cit_a = ce.evaluate(case, obs_missing, grd_a)
    assert grd_a.strict_grounded_claim_rate == 1.0
    assert cit_a.citation_completeness == 0.0
    assert cit_a.citation_precision_proxy is None

    # Case B: Supported claim citing irrelevant S2 -> grounding 1.0, citation precision 0.0
    obs_wrong_cite = EvaluationObservation(
        case_id="ind-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        included_aliases=("S1", "S2"),
        claims=({"claim_id": "c1", "claim_text": "FastAPI uses Pydantic validation.", "supporting_source_ids": ["S2"]},),
    )
    grd_b = ge.evaluate(case, obs_wrong_cite)
    cit_b = ce.evaluate(case, obs_wrong_cite, grd_b)
    assert grd_b.strict_grounded_claim_rate == 1.0
    assert cit_b.citation_precision_proxy == 0.0
    assert cit_b.citation_completeness == 0.0

    # Case C: Mixed citations [S1, S2] -> precision 0.5, completeness 1.0
    obs_mixed = EvaluationObservation(
        case_id="ind-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        included_aliases=("S1", "S2"),
        claims=({"claim_id": "c1", "claim_text": "FastAPI uses Pydantic validation.", "supporting_source_ids": ["S1", "S2"]},),
    )
    grd_c = ge.evaluate(case, obs_mixed)
    cit_c = ce.evaluate(case, obs_mixed, grd_c)
    assert cit_c.citation_precision_proxy == 0.5
    assert cit_c.citation_completeness == 1.0


def test_malformed_fixture_reduces_structured_validity_and_detects_mismatch() -> None:
    svc = LLMEvaluationService()
    case = EvaluationCase(
        case_id="mis-1",
        category=EvaluationCaseType.ANSWERABLE_GROUNDED,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query="Explain FastAPI.",
        evidence_fixtures=(
            ExpectedEvidence(source_id="s1", alias="S1", title="FastAPI", content="FastAPI uses Pydantic validation."),
        ),
        expected_key_concepts=("fastapi",),
        fixture_response={
            "status": "grounded",
            "response_text": "Invalid",
            "json_valid": False,
            "structured_valid": False,
            "claims": [],
            "source_ids": [],
        },
    )
    obs = svc.build_fixture_observation(case)
    res = svc.evaluate_observation(case, obs)
    assert res.structured_output.json_valid is False
    assert res.passed_expected_behavior is False
    agg = QualityReportAggregator().aggregate_slice([res])
    assert agg.structured_validity_rate == 0.0
