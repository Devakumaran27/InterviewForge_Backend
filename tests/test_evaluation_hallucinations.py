"""Unit tests for HallucinationEvaluator."""

from __future__ import annotations

from app.ai.evaluation.citation_evaluator import CitationEvaluator
from app.ai.evaluation.grounding_evaluator import GroundingEvaluator
from app.ai.evaluation.hallucination_evaluator import HallucinationEvaluator
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationObservation,
    ExpectedEvidence,
)


def test_hallucination_rates_distinguish_unsupported_and_contradicted() -> None:
    ge = GroundingEvaluator()
    ce = CitationEvaluator()
    he = HallucinationEvaluator()
    case = EvaluationCase(
        case_id="h-1",
        category=EvaluationCaseType.UNSUPPORTED_CLAIMS,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query="Test",
        evidence_fixtures=(
            ExpectedEvidence(source_id="s1", alias="S1", title="T", content="Embeddings use 768 dimensions."),
        ),
    )
    obs = EvaluationObservation(
        case_id="h-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        included_aliases=("S1",),
        claims=(
            {"claim_id": "c1", "claim_text": "Embeddings use 1536 dimensions.", "supporting_source_ids": ["S1"]},
            {"claim_id": "c2", "claim_text": "Quantum teleportation accelerates SQL.", "supporting_source_ids": ["S1"]},
        ),
    )
    grd = ge.evaluate(case, obs)
    cit = ce.evaluate(case, obs, grd)
    rates = he.evaluate(grd, cit)
    assert rates.contradiction_rate == 0.5
    assert rates.unsupported_claim_rate == 0.5
