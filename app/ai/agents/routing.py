"""Phase 8.5 Conditional routing functions for the LangGraph interview workflow."""

from __future__ import annotations

from app.ai.agents.state import InterviewState


def route_after_initial_question(state: InterviewState) -> str:
    """Route to wait_for_answer or generate_report if initial retrieval exhausted."""
    if state.get("current_question") is None or state.get("next_action") == "questions_exhausted":
        return "generate_report"
    return "wait_for_answer"


def route_after_off_topic(state: InterviewState) -> str:
    """Route off-topic/invalid answers to redirect_candidate; valid answers to scoring."""
    off_topic = state.get("off_topic_result") or {}
    if off_topic.get("should_redirect"):
        return "redirect_candidate"
    return "score_and_analyze_gaps"


def route_after_adaptive_decision(state: InterviewState) -> str:
    """Route completed interviews to generate_report, otherwise generate_follow_up."""
    if state.get("is_completed") or state.get("next_action") == "complete_interview":
        return "generate_report"
    return "generate_follow_up"


def route_after_follow_up(state: InterviewState) -> str:
    """Route follow-up question to wait_for_answer or generate_report if exhausted."""
    if state.get("current_question") is None or state.get("next_action") == "questions_exhausted":
        return "generate_report"
    return "wait_for_answer"
