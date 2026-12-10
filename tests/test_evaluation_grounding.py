"""Unit tests for GroundingEvaluator and heuristic grounding proxies."""

from __future__ import annotations

from app.ai.evaluation.grounding_evaluator import GroundingEvaluator, classify_claim_heuristic
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationMetricStatus,
    EvaluationObservation,
    EvidenceSupportStatus,
    ExpectedEvidence,
)


def test_grounding_evaluator_distinguishes_supported_partial_unsupported_and_contradicted() -> None:
    assert classify_claim_heuristic(
        "Gemini embeddings use 768 dimensions.",
        ("Gemini embeddings use 768 dimensions.",),
    ) == EvidenceSupportStatus.SUPPORTED

    assert classify_claim_heuristic(
        "FastAPI uses Pydantic and caches everything in Redis.",
        ("FastAPI uses Pydantic.",),
    ) == EvidenceSupportStatus.PARTIALLY_SUPPORTED

    assert classify_claim_heuristic(
        "SQL joins shard across quantum clusters.",
        ("SQL joins combine table rows.",),
    ) == EvidenceSupportStatus.UNSUPPORTED

    assert classify_claim_heuristic(
        "Embeddings use 1536 dimensions.",
        ("Embeddings use 768 dimensions.",),
    ) == EvidenceSupportStatus.CONTRADICTED

    assert classify_claim_heuristic(
        "RLS policies do not restrict row access.",
        ("RLS policies restrict row access.",),
    ) == EvidenceSupportStatus.CONTRADICTED


def test_grounding_evaluator_returns_not_evaluated_when_no_claims() -> None:
    ge = GroundingEvaluator()
    case = EvaluationCase(
        case_id="g-01",
        category=EvaluationCaseType.ANSWERABLE_GROUNDED,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query="Test",
        evidence_fixtures=(
            ExpectedEvidence(source_id="s1", alias="S1", title="T", content="Python is typed dynamically."),
        ),
    )
    obs = EvaluationObservation(
        case_id="g-01",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        claims=(),
    )
    assert ge.evaluate(case, obs).status == EvaluationMetricStatus.NOT_EVALUATED
