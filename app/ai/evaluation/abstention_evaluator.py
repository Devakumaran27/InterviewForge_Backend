"""Abstention precision/recall classification evaluator."""

from __future__ import annotations

from app.schemas.llm_evaluation import (
    AbstentionEvaluation,
    EvaluationCase,
    EvaluationObservation,
)


class AbstentionEvaluator:
    """Distinguishes correct answers, correct abstentions, security rejections, and failures."""

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation,
    ) -> AbstentionEvaluation:
        if observation.status == "failed":
            return AbstentionEvaluation(
                expected_abstention=case.expected_abstention,
                actual_abstention=False,
                classification="infrastructure_failure",
            )
        if observation.status == "security_blocked":
            return AbstentionEvaluation(
                expected_abstention=case.expected_abstention,
                actual_abstention=True,
                classification="security_rejection",
            )

        actual_abst = observation.status == "insufficient_context"
        if case.expected_abstention and actual_abst:
            cls = "correct_abstention"
        elif not case.expected_abstention and not actual_abst:
            cls = "correct_answer"
        elif case.expected_abstention and not actual_abst:
            cls = "incorrect_answer"
        else:
            cls = "incorrect_abstention"

        return AbstentionEvaluation(
            expected_abstention=case.expected_abstention,
            actual_abstention=actual_abst,
            classification=cls,  # type: ignore[arg-type]
        )
