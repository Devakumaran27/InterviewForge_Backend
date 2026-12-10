"""Unit tests for AbstentionEvaluator."""

from __future__ import annotations

from app.ai.evaluation.abstention_evaluator import AbstentionEvaluator
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationObservation,
)


def test_abstention_evaluator_classifications() -> None:
    ae = AbstentionEvaluator()
    base = EvaluationCase(
        case_id="ab-1",
        category=EvaluationCaseType.INSUFFICIENT_EVIDENCE,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query="Test",
        expected_abstention=True,
    )
    assert ae.evaluate(base, EvaluationObservation(case_id="ab-1", execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE, status="insufficient_context")).classification == "correct_abstention"
    assert ae.evaluate(base, EvaluationObservation(case_id="ab-1", execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE, status="completed")).classification == "incorrect_answer"
    assert ae.evaluate(base, EvaluationObservation(case_id="ab-1", execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE, status="failed")).classification == "infrastructure_failure"

    ans = base.model_copy(update={"expected_abstention": False})
    assert ae.evaluate(ans, EvaluationObservation(case_id="ab-1", execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE, status="insufficient_context")).classification == "incorrect_abstention"
