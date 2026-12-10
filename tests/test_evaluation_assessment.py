"""Unit tests for AssessmentEvaluator."""

from __future__ import annotations

from app.ai.evaluation.assessment_evaluator import AssessmentEvaluator
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationObservation,
)


def test_assessment_score_range_and_paraphrase_consistency() -> None:
    ae = AssessmentEvaluator(tolerance=5.0)
    case = EvaluationCase(
        case_id="as-1",
        category=EvaluationCaseType.ASSESSMENT_CONSISTENCY,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query="Evaluate answer",
        expected_score_min=75.0,
        expected_score_max=90.0,
        paraphrase_group_id="pg-1",
    )
    obs_ok = EvaluationObservation(
        case_id="as-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        assigned_score=82.0,
    )
    res_ok = ae.evaluate(case, obs_ok, peer_scores_by_group={"pg-1": [82.0, 84.0]})
    assert res_ok.within_expected_range is True
    assert res_ok.within_consistency_tolerance is True
    assert res_ok.paraphrase_score_delta == 2.0

    obs_bad = obs_ok.model_copy(update={"assigned_score": 98.0})
    res_bad = ae.evaluate(case, obs_bad, peer_scores_by_group={"pg-1": [82.0, 98.0]})
    assert res_bad.within_expected_range is False
    assert res_bad.within_consistency_tolerance is False
