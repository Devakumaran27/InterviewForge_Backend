"""Phase 8 Service wrapper for starting and resuming LangGraph interview sessions."""

from __future__ import annotations

from typing import Any

from langgraph.types import Command

from app.ai.agents.graph import build_interview_graph
from app.ai.agents.nodes import WorkflowDependencies
from app.schemas.core_ai import UnifiedCandidateAnswer


def _extract_candidate_snapshot(result: dict[str, Any]) -> dict[str, Any]:
    interrupts = result.get("__interrupt__")
    if interrupts:
        prompt_payload = interrupts[0].value
        return {
            "status": "awaiting_answer",
            "interview_id": result.get("interview_id"),
            "current_round": result.get("current_round", 0),
            "total_rounds": result.get("total_rounds", 8),
            "prompt": prompt_payload,
            "is_completed": False,
        }
    return {
        "status": result.get("completion_status", "completed"),
        "interview_id": result.get("interview_id"),
        "current_round": result.get("current_round", 0),
        "total_rounds": result.get("total_rounds", 8),
        "decision_explanation": result.get("decision_explanation"),
        "final_report": result.get("final_report"),
        "is_completed": bool(result.get("is_completed")),
    }


class InterviewWorkflowService:
    """Manages LangGraph interview sessions with shared dependencies and thread isolation."""

    def __init__(
        self,
        deps: WorkflowDependencies,
        *,
        checkpointer: Any | None = None,
    ) -> None:
        self._deps = deps
        self._graph = build_interview_graph(deps, checkpointer=checkpointer)

    @property
    def graph(self) -> Any:
        return self._graph

    async def start_interview(
        self,
        *,
        interview_id: str,
        job_description: str,
        target_role: str | None = None,
        total_rounds: int = 8,
    ) -> dict[str, Any]:
        """Start a new interview thread and pause at the first question."""
        await self._deps.mcp_gateway.open()
        config = {"configurable": {"thread_id": interview_id}}
        initial_state = {
            "interview_id": interview_id,
            "job_description": job_description,
            "target_role": target_role,
            "total_rounds": max(8, total_rounds),
        }
        result = await self._graph.ainvoke(initial_state, config=config)
        return _extract_candidate_snapshot(result)

    async def submit_answer(
        self,
        *,
        interview_id: str,
        answer: UnifiedCandidateAnswer,
    ) -> dict[str, Any]:
        """Resume an interrupted interview thread with a finalized candidate answer."""
        validated = (
            answer
            if isinstance(answer, UnifiedCandidateAnswer)
            else UnifiedCandidateAnswer.model_validate(answer)
        )
        await self._deps.mcp_gateway.open()
        config = {"configurable": {"thread_id": interview_id}}
        result = await self._graph.ainvoke(Command(resume=validated.model_dump(mode="json")), config=config)
        return _extract_candidate_snapshot(result)

    async def get_state(self, interview_id: str) -> dict[str, Any]:
        """Return the current LangGraph checkpoint state for a thread."""
        config = {"configurable": {"thread_id": interview_id}}
        snapshot = await self._graph.aget_state(config)
        return dict(snapshot.values) if snapshot and snapshot.values else {}

    async def close(self) -> None:
        """Close the shared MCP client gateway cleanly."""
        await self._deps.mcp_gateway.close()
