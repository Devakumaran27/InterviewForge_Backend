"""Structured JSON and schema validity evaluator."""

from __future__ import annotations

from app.schemas.llm_evaluation import (
    EvaluationObservation,
    StructuredOutputEvaluation,
)


class StructuredOutputEvaluator:
    """Evaluates JSON validity and strict Pydantic schema compliance without repair."""

    def evaluate(self, observation: EvaluationObservation) -> StructuredOutputEvaluation:
        if not observation.json_valid:
            return StructuredOutputEvaluation(
                json_valid=False,
                schema_valid=False,
                error_reason="invalid_json",
            )
        if not observation.structured_valid:
            return StructuredOutputEvaluation(
                json_valid=True,
                schema_valid=False,
                error_reason="schema_validation_failed",
            )
        return StructuredOutputEvaluation(json_valid=True, schema_valid=True)
