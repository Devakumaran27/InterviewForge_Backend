"""Phase 8 & Phase 9 Service wrapper for persistent LangGraph interview sessions."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from typing import Any
from uuid import uuid4

from langgraph.types import Command

from app.ai.agents.graph import build_interview_graph
from app.ai.agents.nodes import WorkflowDependencies, generate_follow_up_node
from app.schemas.core_ai import UnifiedCandidateAnswer
from app.schemas.interview import (
    InterviewCompletedError,
    InterviewRecord,
    InterviewStatus,
    InterviewSubmissionRecord,
    InterviewTurnRecord,
    StaleQuestionError,
    SubmissionProcessingStatus,
)
from app.services.interview_recovery_service import (
    InterviewRecoveryService,
    PersistenceRepositories,
)


_BAND_FEEDBACK: dict[str, str] = {
    "strong": "Strong answer demonstrating solid understanding of the core concepts.",
    "adequate": "Solid answer covering the key concepts of the question.",
    "partial": "Partially complete answer with room to expand on key details.",
    "weak": "Brief or incomplete answer; more technical detail would strengthen this area.",
}
_LEAK_TERMS = ("rubric", "weighted_score", "normalized_score", "raw_score", "criterion_id", "reason_code")


def _safe_phrase(text: Any, *, max_len: int = 80) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = " ".join(text.strip().split())
    lower = cleaned.lower()
    if not cleaned or len(cleaned) > max_len or any(t in lower for t in _LEAK_TERMS):
        return ""
    if any(ch in cleaned for ch in ("{", "}", "[", "]")) or "/100" in cleaned:
        return ""
    return cleaned


def build_candidate_safe_feedback(state: dict[str, Any], *, consumed: bool | None = None) -> str:
    """Build deterministic, candidate-safe feedback distinct from adaptive routing explanations."""
    redirect_msg = _safe_phrase(state.get("redirect_message"), max_len=240)
    if redirect_msg:
        return redirect_msg
    off_topic = state.get("off_topic_result")
    if isinstance(off_topic, dict) and off_topic.get("is_off_topic"):
        return _safe_phrase(off_topic.get("redirect_message"), max_len=240) or (
            "Your response appeared off-topic. Please address the current technical question."
        )
    if consumed is False:
        return "Please address the current technical question so we can continue."
    analysis = state.get("answer_analysis")
    if isinstance(analysis, dict) and analysis.get("answer_relevance") == "explicit_unknown":
        return "Thank you for your honesty. We have recorded your response and will adjust accordingly."
    rubric_eval = state.get("rubric_evaluation")
    if not isinstance(rubric_eval, dict):
        return "Your answer has been evaluated and recorded."
    band = str(rubric_eval.get("performance_band") or "").strip().lower()
    parts = [_BAND_FEEDBACK.get(band, "Your answer has been evaluated and recorded.")]
    gaps = state.get("knowledge_gaps") if isinstance(state.get("knowledge_gaps"), dict) else {}
    concepts = [_safe_phrase(c) for c in (gaps.get("demonstrated_concepts") or rubric_eval.get("strengths") or [])]
    safe_concepts = [c for c in concepts if c][:2]
    if safe_concepts:
        parts.append(f"Demonstrated: {', '.join(safe_concepts)}.")
    focus = _safe_phrase(gaps.get("recommended_focus"), max_len=160)
    if focus:
        parts.append(f"Focus next on: {focus}.")
    return " ".join(parts)


def _extract_candidate_snapshot(result: dict[str, Any]) -> dict[str, Any]:
    interrupts = result.get("__interrupt__")
    if interrupts:
        prompt = interrupts[0].value
        return {
            "status": "awaiting_answer",
            "interview_id": result.get("interview_id"),
            "current_round": result.get("current_round", 0),
            "total_rounds": result.get("total_rounds", 8),
            "prompt": prompt,
            "candidate_safe_feedback": build_candidate_safe_feedback(
                prompt if isinstance(prompt, dict) else result
            ),
            "is_completed": False,
        }
    return {
        "status": result.get("completion_status", "completed"),
        "interview_id": result.get("interview_id"),
        "current_round": result.get("current_round", 0),
        "total_rounds": result.get("total_rounds", 8),
        "decision_explanation": result.get("decision_explanation"),
        "candidate_safe_feedback": build_candidate_safe_feedback(result),
        "final_report": result.get("final_report"),
        "is_completed": bool(result.get("is_completed")),
    }


def _compute_payload_fingerprint(answer: UnifiedCandidateAnswer) -> str:
    payload = {
        "question_id": answer.question_id,
        "final_transcript_text": answer.final_transcript_text,
        "input_mode": answer.input_mode.value,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extract_candidate_safe_explanation(val: Any) -> str:
    """Extract candidate-readable explanation text from dict, model, or historical dict string."""
    if isinstance(val, dict):
        text = val.get("explanation") or val.get("candidate_message") or val.get("summary") or ""
        return str(text).strip() if isinstance(text, str) else ""
    if hasattr(val, "explanation") and isinstance(getattr(val, "explanation", None), str):
        return str(val.explanation).strip()
    if not isinstance(val, str):
        return ""
    cleaned = val.strip()
    if not cleaned.startswith("{"):
        return cleaned
    if len(cleaned) > 10_000:
        return ""
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        try:
            parsed = ast.literal_eval(cleaned)
        except (ValueError, SyntaxError):
            return ""
    return extract_candidate_safe_explanation(parsed) if isinstance(parsed, dict) else ""


def extract_canonical_evaluation_score(
    new_state: dict[str, Any],
    *,
    consumed: bool,
    expected_round: int | None = None,
    question_id: str | None = None,
) -> float | None:
    """Extract canonical normalized_score (0..100) for the committed turn, rejecting invalid values."""
    if not consumed:
        return None
    raw_val: Any = None
    rubric_eval = new_state.get("rubric_evaluation")
    if isinstance(rubric_eval, dict) and rubric_eval.get("normalized_score") is not None:
        raw_val = rubric_eval.get("normalized_score")
    else:
        convo = new_state.get("conversation_history")
        last = convo[-1] if isinstance(convo, list) and convo and isinstance(convo[-1], dict) else None
        target_round = expected_round if expected_round is not None else new_state.get("current_round")
        round_ok = target_round is None or last is None or last.get("round") == target_round
        qid_ok = question_id is None or last is None or last.get("question_id") in (None, question_id)
        if last is not None and round_ok and qid_ok:
            raw_val = last.get("score")
    if raw_val is None or isinstance(raw_val, bool):
        return None
    try:
        score = float(raw_val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score) or score < 0.0 or score > 100.0:
        return None
    return round(score, 2)


class InterviewWorkflowService:
    """Manages LangGraph interview sessions with optional PostgreSQL persistence."""

    def __init__(
        self,
        deps: WorkflowDependencies,
        *,
        checkpointer: Any | None = None,
        persistence: PersistenceRepositories | None = None,
        require_persistent_checkpointer: bool = False,
    ) -> None:
        self._deps = deps
        self._persistence = persistence
        self._graph = build_interview_graph(
            deps,
            checkpointer=checkpointer,
            require_persistent_checkpointer=require_persistent_checkpointer,
        )
        self._recovery = InterviewRecoveryService(self._graph, persistence) if persistence else None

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
        create_record: bool = True,
    ) -> dict[str, Any]:
        """Start a new interview thread and pause at the first question."""
        await self._deps.mcp_gateway.open()
        planned = max(8, total_rounds)
        if create_record and self._persistence is not None:
            await self._persistence.interviews.create_interview(
                InterviewRecord(
                    interview_id=interview_id,
                    thread_id=interview_id,
                    job_description=job_description,
                    target_role=target_role,
                    seniority="unknown",
                    interview_status=InterviewStatus.CREATED,
                    planned_rounds=planned,
                )
            )
        config = {"configurable": {"thread_id": interview_id}}
        initial_state = {
            "interview_id": interview_id,
            "job_description": job_description,
            "target_role": target_role,
            "total_rounds": planned,
        }
        result = await self._graph.ainvoke(initial_state, config=config)
        if self._recovery is not None:
            await self._recovery.reconcile_from_checkpoint(interview_id)
        return _extract_candidate_snapshot(result)

    async def submit_answer(
        self,
        *,
        interview_id: str,
        answer: UnifiedCandidateAnswer,
        submission_id: str | None = None,
    ) -> dict[str, Any]:
        """Resume an interrupted interview thread with durable idempotency and locking."""
        validated = (
            answer
            if isinstance(answer, UnifiedCandidateAnswer)
            else UnifiedCandidateAnswer.model_validate(answer)
        )
        await self._deps.mcp_gateway.open()
        if self._persistence is None:
            config = {"configurable": {"thread_id": interview_id}}
            result = await self._graph.ainvoke(Command(resume=validated.model_dump(mode="json")), config=config)
            return _extract_candidate_snapshot(result)

        sub_id = submission_id or f"sub_{uuid4().hex}"
        async with self._persistence.interviews.acquire_interview_lock(interview_id):
            return await self._submit_persistent_locked(interview_id, validated, sub_id)

    async def _submit_persistent_locked(
        self,
        interview_id: str,
        answer: UnifiedCandidateAnswer,
        submission_id: str,
    ) -> dict[str, Any]:
        assert self._persistence is not None and self._recovery is not None
        interview = await self._persistence.interviews.get_interview(interview_id)
        if interview is None:
            raise KeyError(f"Interview '{interview_id}' not found.")
        if interview.interview_status == InterviewStatus.COMPLETED:
            raise InterviewCompletedError(f"Interview '{interview_id}' is already completed.")

        fingerprint = _compute_payload_fingerprint(answer)
        status, existing = await self._persistence.submissions.register_submission(
            InterviewSubmissionRecord(
                submission_id=submission_id,
                interview_id=interview_id,
                question_id=answer.question_id,
                payload_fingerprint=fingerprint,
                processing_status=SubmissionProcessingStatus.PENDING,
            )
        )
        if status == "existing" and existing.processing_status == SubmissionProcessingStatus.COMPLETED:
            if existing.candidate_safe_result is not None:
                return existing.candidate_safe_result
        if status == "existing":
            reconciled = await self._reconcile_existing_submission(interview_id, submission_id)
            if reconciled is not None:
                return reconciled

        state = await self.get_state(interview_id)
        active_qid = (state.get("current_question") or {}).get("question_id")
        if answer.question_id != active_qid:
            await self._persistence.submissions.mark_submission_failed(
                interview_id,
                submission_id,
                {"reason": "stale_question_id", "expected": active_qid},
            )
            raise StaleQuestionError("Candidate answer question_id does not match active question.")

        prev_round = int(state.get("current_round", 0))
        return await self._execute_and_persist_turn(
            interview_id, answer, submission_id, prev_round, state
        )

    async def _reconcile_existing_submission(
        self,
        interview_id: str,
        submission_id: str,
    ) -> dict[str, Any] | None:
        assert self._persistence is not None and self._recovery is not None
        turns = await self._persistence.turns.get_conversation_history(interview_id)
        if any(t.submission_id == submission_id for t in turns):
            snapshot = await self._recovery.recover_interview(interview_id)
            await self._persistence.submissions.mark_submission_completed(
                interview_id, submission_id, snapshot
            )
            return snapshot
        return None

    async def _execute_and_persist_turn(
        self,
        interview_id: str,
        answer: UnifiedCandidateAnswer,
        submission_id: str,
        prev_round: int,
        prev_state: dict[str, Any],
    ) -> dict[str, Any]:
        assert self._persistence is not None and self._recovery is not None
        config = {"configurable": {"thread_id": interview_id}}
        try:
            result = await self._graph.ainvoke(
                Command(resume=answer.model_dump(mode="json")),
                config=config,
            )
        except Exception as exc:
            await self._persistence.submissions.mark_submission_failed(
                interview_id,
                submission_id,
                {"error_type": type(exc).__name__},
            )
            raise

        new_state = await self._recovery.reconcile_from_checkpoint(interview_id)
        await self._persist_turn_record(interview_id, answer, submission_id, prev_round, prev_state, new_state)
        snapshot = _extract_candidate_snapshot(result)
        consumed = int(new_state.get("current_round", prev_round)) > prev_round
        snapshot["consumed_scored_round"] = consumed
        snapshot["candidate_safe_feedback"] = build_candidate_safe_feedback(new_state, consumed=consumed)
        await self._persistence.submissions.mark_submission_completed(interview_id, submission_id, snapshot)
        return snapshot

    async def _persist_turn_record(
        self,
        interview_id: str,
        answer: UnifiedCandidateAnswer,
        submission_id: str,
        prev_round: int,
        prev_state: dict[str, Any],
        new_state: dict[str, Any],
    ) -> None:
        assert self._persistence is not None
        new_round = int(new_state.get("current_round", prev_round))
        consumed = new_round > prev_round
        history = await self._persistence.turns.get_conversation_history(interview_id)
        same_q_attempts = sum(1 for t in history if t.question_id == answer.question_id)
        score_val = extract_canonical_evaluation_score(
            new_state, consumed=consumed, expected_round=new_round, question_id=answer.question_id
        )
        raw_expl = new_state.get("decision_explanation") or new_state.get("redirect_message") or ""
        turn = InterviewTurnRecord(
            turn_id=uuid4(),
            interview_id=interview_id,
            question_id=answer.question_id,
            submission_id=submission_id,
            round_number=new_round if consumed else prev_round + 1,
            attempt_number=same_q_attempts + 1,
            candidate_answer=answer.final_transcript_text,
            answer_input_mode=answer.input_mode.value,
            difficulty=str(prev_state.get("current_difficulty") or "medium"),
            evaluation_score=score_val,
            adaptive_decision=str(new_state.get("next_action") or ("redirect" if not consumed else "scored")),
            candidate_safe_explanation=extract_candidate_safe_explanation(raw_expl),
            consumed_scored_round=consumed,
            is_off_topic=not consumed,
        )
        await self._persistence.turns.persist_turn(turn)

    async def recover_exhausted_interview(self, interview_id: str) -> dict[str, Any]:
        """Idempotently recover a prematurely exhausted interview without altering scored turns."""
        if self._persistence is None or self._recovery is None:
            raise ValueError("Persistent workflow services are required for interview recovery.")
        async with self._persistence.interviews.acquire_interview_lock(interview_id):
            record = await self._persistence.interviews.get_interview(interview_id)
            if record is None:
                raise KeyError(f"Unknown interview_id '{interview_id}'.")
            state = await self.get_state(interview_id)
            if record.interview_status == InterviewStatus.IN_PROGRESS and state.get("current_question"):
                return state
            if record.interview_status != InterviewStatus.QUESTIONS_EXHAUSTED:
                raise ValueError(f"Cannot recover interview in status '{record.interview_status.value}'.")
            if record.completed_scored_rounds >= record.planned_rounds:
                raise InterviewCompletedError("Interview already reached planned_rounds.")
            patch = await generate_follow_up_node(state, self._deps)  # type: ignore[arg-type]
            if patch.get("current_question") is None:
                raise ValueError("No eligible recovery questions available.")
            patch["next_action"] = "next_question"
            patch["completion_status"] = "in_progress"
            patch["is_completed"] = False
            config = {"configurable": {"thread_id": interview_id}}
            await self._graph.aupdate_state(config, patch, as_node="generate_follow_up")
            await self._recovery.reconcile_from_checkpoint(interview_id)
            return await self.get_state(interview_id)

    async def get_state(self, interview_id: str) -> dict[str, Any]:
        """Return the current LangGraph checkpoint state for a thread."""
        config = {"configurable": {"thread_id": interview_id}}
        snapshot = await self._graph.aget_state(config)
        return dict(snapshot.values) if snapshot and snapshot.values else {}

    async def close(self) -> None:
        """Close the shared MCP client gateway cleanly."""
        await self._deps.mcp_gateway.close()
