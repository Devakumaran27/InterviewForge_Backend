"""Unit tests for RelevanceEvaluator."""

from __future__ import annotations

from app.ai.evaluation.relevance_evaluator import RelevanceEvaluator
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationMetricStatus,
    EvaluationObservation,
)


def test_relevance_handles_alternatives_negation_and_empty_concepts() -> None:
    ev = RelevanceEvaluator()
    case = EvaluationCase(
        case_id="rel-1",
        category=EvaluationCaseType.ANSWERABLE_GROUNDED,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query="Explain pgvector cosine similarity.",
        expected_key_concepts=("cosine similarity", "pgvector"),
        acceptable_alternatives={"pgvector": ("vector extension",)},
    )
    obs_ok = EvaluationObservation(
        case_id="rel-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        response_text="The PostgreSQL vector extension supports cosine similarity.",
    )
    res_ok = ev.evaluate(case, obs_ok)
    assert res_ok.concept_coverage == 1.0

    obs_neg = EvaluationObservation(
        case_id="rel-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        response_text="PostgreSQL does not use cosine similarity here.",
    )
    res_neg = ev.evaluate(case, obs_neg)
    assert "cosine similarity" in res_neg.negated_concepts

    case_empty = case.model_copy(update={"expected_key_concepts": ()})
    assert ev.evaluate(case_empty, obs_ok).status == EvaluationMetricStatus.NOT_EVALUATED
