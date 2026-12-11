"""Phase 6.10 Deterministic Off-Topic Detector."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableLambda

from app.schemas.core_ai import AnswerAnalysisResult, OffTopicDetectionResult


class OffTopicDetector:
    """Detects off-topic or invalid candidate responses without extra LLM calls."""

    def detect(
        self,
        *,
        analysis: AnswerAnalysisResult,
        question_text: str,
    ) -> OffTopicDetectionResult:
        """Classify whether the finalized answer should be redirected or scored."""
        relevance = analysis.answer_relevance

        if relevance == "off_topic":
            return OffTopicDetectionResult(
                relevance=relevance,
                is_off_topic=True,
                should_redirect=True,
                consumes_scored_round=False,
                reason_code="off_topic_response",
                redirect_message=(
                    "Let's stay focused on the interview. "
                    f"Please answer the current question: {question_text}"
                ),
            )

        if relevance == "empty_or_invalid":
            return OffTopicDetectionResult(
                relevance=relevance,
                is_off_topic=False,
                should_redirect=True,
                consumes_scored_round=False,
                reason_code="empty_or_invalid_answer",
                redirect_message=(
                    "That response could not be evaluated as a technical answer. "
                    "Please provide a complete response to the current question."
                ),
            )

        reason_code = (
            "explicit_unknown_legitimate"
            if relevance == "explicit_unknown"
            else "relevant_technical_answer"
        )
        return OffTopicDetectionResult(
            relevance=relevance,
            is_off_topic=False,
            should_redirect=False,
            consumes_scored_round=True,
            reason_code=reason_code,
            redirect_message=None,
        )

    def as_runnable(self) -> RunnableLambda[dict[str, Any], OffTopicDetectionResult]:
        """Expose OffTopicDetector.detect as a langchain-core RunnableLambda."""
        return RunnableLambda(
            lambda payload: self.detect(
                analysis=payload["analysis"],
                question_text=payload["question_text"],
            ),
            name="core_ai:off_topic_detector",
        )
