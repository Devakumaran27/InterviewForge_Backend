"""Phase 8.4 Compiled LangGraph StateGraph builder for InterviewForge AI."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.ai.agents.nodes import (
    WorkflowDependencies,
    adaptive_router_node,
    analyze_jd_node,
    evaluate_answer_node,
    extract_competencies_node,
    generate_follow_up_node,
    generate_report_node,
    redirect_candidate_node,
    retrieve_question_node,
    score_and_analyze_gaps_node,
    wait_for_answer_node,
)
from app.ai.agents.routing import (
    route_after_adaptive_decision,
    route_after_follow_up,
    route_after_initial_question,
    route_after_off_topic,
)
from app.ai.agents.state import InterviewState


def _resolve_checkpointer(checkpointer: Any | None, require_persistent: bool) -> Any:
    if checkpointer is not None:
        return checkpointer
    if require_persistent:
        raise ValueError("Persistent checkpointer is required and cannot fall back to InMemorySaver.")
    return InMemorySaver()


def build_interview_graph(
    deps: WorkflowDependencies,
    *,
    checkpointer: Any | None = None,
    require_persistent_checkpointer: bool = False,
) -> Any:
    """Build and compile the adaptive interview LangGraph StateGraph."""
    builder = StateGraph(InterviewState)

    async def _analyze_jd(state: InterviewState) -> dict[str, Any]:
        return await analyze_jd_node(state, deps)

    def _extract_competencies(state: InterviewState) -> dict[str, Any]:
        return extract_competencies_node(state, deps)

    async def _retrieve_question(state: InterviewState) -> dict[str, Any]:
        return await retrieve_question_node(state, deps)

    async def _evaluate_answer(state: InterviewState) -> dict[str, Any]:
        return await evaluate_answer_node(state, deps)

    def _redirect_candidate(state: InterviewState) -> dict[str, Any]:
        return redirect_candidate_node(state, deps)

    async def _score_and_analyze_gaps(state: InterviewState) -> dict[str, Any]:
        return await score_and_analyze_gaps_node(state, deps)

    def _adaptive_router(state: InterviewState) -> dict[str, Any]:
        return adaptive_router_node(state, deps)

    async def _generate_follow_up(state: InterviewState) -> dict[str, Any]:
        return await generate_follow_up_node(state, deps)

    async def _generate_report(state: InterviewState) -> dict[str, Any]:
        return await generate_report_node(state, deps)

    builder.add_node("analyze_jd", _analyze_jd)
    builder.add_node("extract_competencies", _extract_competencies)
    builder.add_node("retrieve_question", _retrieve_question)
    builder.add_node("wait_for_answer", wait_for_answer_node)
    builder.add_node("evaluate_answer", _evaluate_answer)
    builder.add_node("redirect_candidate", _redirect_candidate)
    builder.add_node("score_and_analyze_gaps", _score_and_analyze_gaps)
    builder.add_node("adaptive_router", _adaptive_router)
    builder.add_node("generate_follow_up", _generate_follow_up)
    builder.add_node("generate_report", _generate_report)

    builder.add_edge(START, "analyze_jd")
    builder.add_edge("analyze_jd", "extract_competencies")
    builder.add_edge("extract_competencies", "retrieve_question")
    builder.add_conditional_edges("retrieve_question", route_after_initial_question)
    builder.add_edge("wait_for_answer", "evaluate_answer")
    builder.add_conditional_edges("evaluate_answer", route_after_off_topic)
    builder.add_edge("redirect_candidate", "wait_for_answer")
    builder.add_edge("score_and_analyze_gaps", "adaptive_router")
    builder.add_conditional_edges("adaptive_router", route_after_adaptive_decision)
    builder.add_conditional_edges("generate_follow_up", route_after_follow_up)
    builder.add_edge("generate_report", END)

    return builder.compile(checkpointer=_resolve_checkpointer(checkpointer, require_persistent_checkpointer))
