"""Phase 6.11 Candidate-Safe Decision Explanation Generator."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableLambda

from app.schemas.core_ai import (
    AdaptiveDifficultyDecision,
    DecisionExplanationResult,
    FollowUpGenerationResult,
    OffTopicDetectionResult,
)
from app.schemas.question import DifficultyLevel


def _build_adaptive_explanation(
    decision: AdaptiveDifficultyDecision,
    actual_next_diff: DifficultyLevel,
) -> str:
    action = decision.next_action
    if action == "complete_interview":
        return (
            "The planned interview rounds are complete. "
            "Your assessment report can now be prepared."
        )
    if action == "switch_competency":
        return (
            "We are moving to another required skill to assess broader "
            "technical understanding."
        )
    if action == "increase_difficulty":
        if actual_next_diff != decision.previous_difficulty:
            return (
                "You demonstrated a strong understanding of the current topic, "
                "so the next question will be more advanced."
            )
        return (
            "You demonstrated a strong understanding of the current topic, and "
            f"the next question will continue at {actual_next_diff} difficulty."
        )
    if action == "decrease_difficulty":
        if actual_next_diff != decision.previous_difficulty:
            return (
                "The next question will focus on a foundational concept before "
                "progressing to more advanced material."
            )
        return (
            "The next question will continue reinforcing foundational concepts "
            f"at {actual_next_diff} difficulty."
        )
    return (
        "Your answer showed partial understanding. The next question will "
        "explore this topic in more detail."
    )


class DecisionExplanationGenerator:
    """Produces concise, candidate-safe explanations for adaptive routing decisions."""

    def generate(
        self,
        *,
        off_topic_result: OffTopicDetectionResult,
        current_difficulty: DifficultyLevel,
        current_competency_id: str,
        adaptive_decision: AdaptiveDifficultyDecision | None = None,
        follow_up_result: FollowUpGenerationResult | None = None,
    ) -> DecisionExplanationResult:
        """Generate a candidate-safe explanation from validated routing results."""
        if off_topic_result.should_redirect:
            if off_topic_result.is_off_topic:
                return DecisionExplanationResult(
                    decision_type="off_topic_redirect",
                    reason_code=off_topic_result.reason_code,
                    explanation=(
                        "Your response was unrelated to the current question, "
                        "so the interview will remain on the same topic."
                    ),
                    previous_difficulty=current_difficulty,
                    next_difficulty=current_difficulty,
                    target_competency_id=current_competency_id,
                )
            return DecisionExplanationResult(
                decision_type="invalid_answer_retry",
                reason_code=off_topic_result.reason_code,
                explanation=(
                    "A valid technical response is required before scoring, "
                    "so the interview will remain on the current question."
                ),
                previous_difficulty=current_difficulty,
                next_difficulty=current_difficulty,
                target_competency_id=current_competency_id,
            )

        if adaptive_decision is None:
            raise ValueError("adaptive_decision is required when answer is not redirected.")

        actual_next_diff = (
            follow_up_result.next_difficulty
            if follow_up_result is not None
            else adaptive_decision.next_difficulty
        )
        if follow_up_result is not None and follow_up_result.generation_status == "exhausted":
            return DecisionExplanationResult(
                decision_type="question_exhausted",
                reason_code=follow_up_result.reason_code,
                explanation=(
                    "No additional eligible questions remain for the current skill, "
                    "so the session will adjust before continuing."
                ),
                previous_difficulty=adaptive_decision.previous_difficulty,
                next_difficulty=actual_next_diff,
                target_competency_id=adaptive_decision.target_competency_id,
            )

        decision_type = (
            "interview_complete"
            if adaptive_decision.next_action == "complete_interview"
            else "adaptive_follow_up"
        )
        return DecisionExplanationResult(
            decision_type=decision_type,
            reason_code=adaptive_decision.reason_code,
            explanation=_build_adaptive_explanation(adaptive_decision, actual_next_diff),
            previous_difficulty=adaptive_decision.previous_difficulty,
            next_difficulty=actual_next_diff,
            target_competency_id=adaptive_decision.target_competency_id,
        )

    def as_runnable(self) -> RunnableLambda[dict[str, Any], DecisionExplanationResult]:
        """Expose DecisionExplanationGenerator.generate as a RunnableLambda."""
        return RunnableLambda(
            lambda payload: self.generate(**payload),
            name="core_ai:decision_explanation_generator",
        )
