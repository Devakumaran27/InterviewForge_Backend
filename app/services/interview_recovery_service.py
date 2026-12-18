"""Phase 9.5 & 9.7 Interview recovery and checkpoint-to-relational reconciliation service."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.database.assessment_repository import PostgresAssessmentRepository
from app.database.interview_repository import PostgresInterviewRepository
from app.database.submission_repository import PostgresSubmissionRepository
from app.database.turn_repository import PostgresTurnRepository
from app.schemas.interview import (
    AssessmentReportRecord,
    CompetencyScoreRecord,
    InterviewRecord,
    InterviewStatus,
)


@dataclass(slots=True)
class PersistenceRepositories:
    """Container for all interview persistence repositories."""

    interviews: PostgresInterviewRepository
    turns: PostgresTurnRepository
    assessments: PostgresAssessmentRepository
    submissions: PostgresSubmissionRepository

    @classmethod
    def default(cls) -> PersistenceRepositories:
        return cls(
            interviews=PostgresInterviewRepository(),
            turns=PostgresTurnRepository(),
            assessments=PostgresAssessmentRepository(),
            submissions=PostgresSubmissionRepository(),
        )


def build_competency_records(interview_id: str, state: dict[str, Any]) -> list[CompetencyScoreRecord]:
    """Project LangGraph competency scores into CompetencyScoreRecord items."""
    scores_map = state.get("competency_scores") or {}
    profile = state.get("competency_profile") or {}
    comp_list = profile.get("competencies") or state.get("competencies") or []
    records: list[CompetencyScoreRecord] = []
    for comp in comp_list:
        cid = comp.get("competency_id", "")
        raw_scores = [float(s) for s in scores_map.get(cid, [])]
        avg = round(sum(raw_scores) / len(raw_scores), 2) if raw_scores else 0.0
        records.append(
            CompetencyScoreRecord(
                interview_id=interview_id,
                competency_id=cid,
                skill=str(comp.get("skill", cid)),
                rounds_assessed=len(raw_scores),
                aggregated_score=avg,
                assessment_evidence=[{"scores": raw_scores}],
            )
        )
    return records


def build_report_record(interview_id: str, final_report: dict[str, Any]) -> AssessmentReportRecord:
    """Convert FinalInterviewAssessment payload into an AssessmentReportRecord."""
    return AssessmentReportRecord(
        report_id=uuid4(),
        interview_id=interview_id,
        overall_score=float(final_report.get("overall_score", 0.0)),
        competency_breakdown=list(final_report.get("competency_scores", [])),
        strengths=[
            s if isinstance(s, dict) else {"summary": str(s)}
            for s in (final_report.get("strengths") or [])
        ],
        knowledge_gaps=list(final_report.get("knowledge_gaps", [])),
        recommended_resources=list(final_report.get("recommended_resources", [])),
        completion_status=str(final_report.get("completion_status", "completed")),
        structured_payload=dict(final_report),
    )


class InterviewRecoveryService:
    """Recovers interviews from PostgreSQL checkpoints and reconciles projections."""

    def __init__(self, graph: Any, repos: PersistenceRepositories) -> None:
        self._graph = graph
        self._repos = repos

    async def reconcile_from_checkpoint(self, interview_id: str) -> dict[str, Any]:
        """Reconcile relational projections from the authoritative LangGraph checkpoint."""
        config = {"configurable": {"thread_id": interview_id}}
        snapshot = await self._graph.aget_state(config)
        state = dict(snapshot.values) if snapshot and snapshot.values else {}
        if not state:
            return {}
        is_done = bool(state.get("is_completed"))
        status = InterviewStatus(state.get("completion_status", "in_progress"))
        if is_done:
            status = InterviewStatus.COMPLETED
        await self._repos.interviews.update_interview_status(
            interview_id,
            status=status,
            completed_scored_rounds=int(state.get("current_round", 0)),
            current_competency_id=state.get("current_competency_id"),
            current_difficulty=state.get("current_difficulty"),
            completed_at=datetime.now(timezone.utc) if is_done else None,
        )
        comp_records = build_competency_records(interview_id, state)
        await self._repos.assessments.upsert_competency_scores(comp_records)
        if is_done and state.get("final_report"):
            await self._repos.assessments.save_assessment_report(
                build_report_record(interview_id, state["final_report"])
            )
        return state

    async def recover_interview(self, interview_id: str) -> dict[str, Any]:
        """Recover an existing interview session ready for candidate continuation."""
        record: InterviewRecord | None = await self._repos.interviews.get_interview(interview_id)
        if record is None:
            raise KeyError(f"Interview '{interview_id}' not found.")
        config = {"configurable": {"thread_id": record.thread_id}}
        snapshot = await self._graph.aget_state(config)
        state = dict(snapshot.values) if snapshot and snapshot.values else {}
        if not state:
            raise RuntimeError(f"No durable checkpoint found for interview '{interview_id}'.")
        await self.reconcile_from_checkpoint(interview_id)
        if state.get("is_completed"):
            report = await self._repos.assessments.get_assessment_report(interview_id)
            return {
                "status": "completed",
                "interview_id": interview_id,
                "current_round": int(state.get("current_round", 0)),
                "total_rounds": int(state.get("total_rounds", 8)),
                "final_report": report.structured_payload if report else state.get("final_report"),
                "is_completed": True,
            }
        interrupts = getattr(snapshot, "tasks", None) or ()
        prompt = None
        for task in interrupts:
            if getattr(task, "interrupts", None):
                prompt = task.interrupts[0].value
                break
        if prompt is None:
            prompt = {
                "interview_id": interview_id,
                "round_number": int(state.get("current_round", 0)) + 1,
                "candidate_question": state.get("candidate_question"),
                "redirect_message": state.get("redirect_message"),
                "decision_explanation": state.get("decision_explanation"),
            }
        return {
            "status": "awaiting_answer",
            "interview_id": interview_id,
            "current_round": int(state.get("current_round", 0)),
            "total_rounds": int(state.get("total_rounds", 8)),
            "prompt": prompt,
            "is_completed": False,
        }
