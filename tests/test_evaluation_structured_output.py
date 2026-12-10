"""Unit tests for StructuredOutputEvaluator."""

from __future__ import annotations

from app.ai.evaluation.structured_output_evaluator import StructuredOutputEvaluator
from app.schemas.llm_evaluation import EvaluationExecutionMode, EvaluationObservation


def test_structured_output_evaluator_flags_malformed_json_and_invalid_schema() -> None:
    ev = StructuredOutputEvaluator()
    bad_json = EvaluationObservation(
        case_id="so-1",
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
        status="completed",
        json_valid=False,
        structured_valid=False,
    )
    assert ev.evaluate(bad_json).error_reason == "invalid_json"

    bad_schema = bad_json.model_copy(update={"json_valid": True, "structured_valid": False})
    assert ev.evaluate(bad_schema).error_reason == "schema_validation_failed"

    ok = bad_json.model_copy(update={"json_valid": True, "structured_valid": True})
    assert ev.evaluate(ok).schema_valid is True
