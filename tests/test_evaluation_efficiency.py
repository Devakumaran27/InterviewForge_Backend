"""Unit tests for EfficiencyEvaluator."""

from __future__ import annotations

from app.ai.evaluation.efficiency_evaluator import EfficiencyEvaluator
from app.schemas.llm_evaluation import EvaluationExecutionMode, EvaluationObservation


def test_efficiency_evaluator_never_treats_mock_tokens_as_actual_provider_usage() -> None:
    ee = EfficiencyEvaluator()
    mock_obs = EvaluationObservation(
        case_id="ef-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        estimated_input_tokens=150,
        reserved_tokens=500,
        actual_total_tokens=200,
        token_usage_is_mocked=True,
        latency_ms=12.5,
    )
    mock_res = ee.evaluate(mock_obs)
    assert mock_res.actual_total_tokens is None
    assert mock_res.reservation_utilization is None

    live_obs = mock_obs.model_copy(update={"token_usage_is_mocked": False})
    live_res = ee.evaluate(live_obs)
    assert live_res.actual_total_tokens == 200
    assert live_res.reservation_utilization == 0.4
