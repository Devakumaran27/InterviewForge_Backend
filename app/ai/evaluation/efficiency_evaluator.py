"""Token accounting and latency efficiency evaluator."""

from __future__ import annotations

from app.schemas.llm_evaluation import EfficiencyEvaluation, EvaluationObservation


class EfficiencyEvaluator:
    """Captures estimated vs actual tokens (never treating mock tokens as live usage)."""

    def evaluate(self, observation: EvaluationObservation) -> EfficiencyEvaluation:
        utilization: float | None = None
        if (
            not observation.token_usage_is_mocked
            and observation.actual_total_tokens is not None
            and observation.reserved_tokens
        ):
            utilization = round(observation.actual_total_tokens / observation.reserved_tokens, 4)

        return EfficiencyEvaluation(
            estimated_input_tokens=observation.estimated_input_tokens,
            reserved_tokens=observation.reserved_tokens,
            actual_total_tokens=(
                observation.actual_total_tokens if not observation.token_usage_is_mocked else None
            ),
            token_usage_is_mocked=observation.token_usage_is_mocked,
            reservation_utilization=utilization,
            latency_ms=round(observation.latency_ms, 3),
        )
