"""Phase 13A.9 Bridge connecting finalized voice transcripts to LangGraph."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from typing import Any

from app.ai.speech.concept_tracker import TrustedConceptContext
from app.ai.speech.exceptions import VoicePayloadError
from app.schemas.core_ai import AnswerInputMode, ExpectedConceptSpec, UnifiedCandidateAnswer
from app.schemas.interview import InterviewCompletedError, StaleQuestionError
from app.schemas.voice import (
    ApprovedInterviewerResponse,
    ServerCurrentQuestionEvent,
    ServerInterviewCompletedEvent,
    ServerInterviewResponseEvent,
    ServerSubmissionAcceptedEvent,
)
from app.services.interview_workflow_service import (
    InterviewWorkflowService,
    build_candidate_safe_feedback,
)
from app.services.voice_synthesis_service import VoiceSynthesisOutcome, VoiceSynthesisService


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_voice_submission_id(*, interview_id: str, question_id: str, recording_id: str) -> str:
    """Derive a deterministic submission_id per logical voice answer attempt."""
    digest = hashlib.sha256(f"voice:{interview_id}:{question_id}:{recording_id}".encode("utf-8")).hexdigest()[:16]
    return f"vsub_{digest}"


def _extract_trusted_concept_context(
    interview_id: str, question_id: str, state: dict[str, Any]
) -> TrustedConceptContext | None:
    cur_q = state.get("current_question") or {}
    rubric = state.get("current_rubric") or {}
    raw_names: list[str] = list(cur_q.get("expected_concepts") or [])
    for crit in rubric.get("criteria") or []:
        if isinstance(crit, dict) and crit.get("concept"):
            raw_names.append(str(crit["concept"]))
    seen: set[str] = set()
    specs: list[ExpectedConceptSpec] = []
    for idx, name in enumerate(raw_names):
        cleaned = str(name).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            specs.append(ExpectedConceptSpec(concept_id=f"c_{idx}_{question_id[:16]}", concept_name=cleaned))
    if not specs:
        return None
    return TrustedConceptContext(interview_id=interview_id, question_id=question_id, expected_concepts=tuple(specs))


@dataclass(frozen=True, slots=True)
class VoiceTurnBinding:
    """Trusted server-side question binding and concept context for one turn."""

    interview_id: str
    question_id: str
    question_text: str
    difficulty: str
    round_number: int
    response_id: str
    concept_context: TrustedConceptContext | None

    def to_question_event(self) -> ServerCurrentQuestionEvent:
        return ServerCurrentQuestionEvent(
            interview_id=self.interview_id,
            question_id=self.question_id,
            question_text=self.question_text,
            difficulty=self.difficulty,
            round_number=self.round_number,
            response_id=self.response_id,
            timestamp=_utc_iso(),
        )

    def to_approved_tts(self, *, recording_id: str | None = None) -> ApprovedInterviewerResponse:
        return ApprovedInterviewerResponse(
            interview_id=self.interview_id,
            response_id=self.response_id,
            response_kind="question",
            text=self.question_text,
            recording_id=recording_id,
        )


@dataclass(frozen=True, slots=True)
class VoiceSubmissionRequest:
    """Validated finalized speech payload ready for UnifiedCandidateAnswer conversion."""

    interview_id: str
    question_id: str
    recording_id: str
    transcript: str
    revision: int
    input_mode: AnswerInputMode
    finalization_source: str
    was_manual_completion: bool
    submission_id: str


@dataclass(frozen=True, slots=True)
class VoiceSubmissionResult:
    """Candidate-safe LangGraph evaluation projection and optional TTS prompt."""

    accepted_event: ServerSubmissionAcceptedEvent
    response_event: ServerInterviewResponseEvent
    completed_event: ServerInterviewCompletedEvent | None
    approved_tts_response: ApprovedInterviewerResponse | None


class VoiceInterviewBridge:
    """Connects authenticated voice turns to InterviewWorkflowService and TTS."""

    def __init__(
        self,
        *,
        workflow_service: InterviewWorkflowService,
        synthesis_service: VoiceSynthesisService | None = None,
    ) -> None:
        self._workflow = workflow_service
        self._synthesis = synthesis_service

    @property
    def synthesis_service(self) -> VoiceSynthesisService | None:
        return self._synthesis

    async def resolve_active_turn(self, interview_id: str) -> VoiceTurnBinding:
        """Load active pending question and trusted concept context from LangGraph state."""
        state = await self._workflow.get_state(interview_id)
        if not state:
            raise KeyError(f"Interview '{interview_id}' has no active workflow state.")
        if bool(state.get("is_completed")):
            raise InterviewCompletedError(f"Interview '{interview_id}' is already completed.")
        cq = state.get("candidate_question") or {}
        cur_q = state.get("current_question") or {}
        qid = str(cq.get("question_id") or cur_q.get("question_id") or "").strip()
        qtext = str(cq.get("question_text") or cur_q.get("question_text") or "").strip()
        if not qid or not qtext:
            raise StaleQuestionError("Interview has no active pending question.")
        difficulty = str(cq.get("difficulty") or cur_q.get("difficulty") or "medium")
        round_num = max(1, int(state.get("current_round", 0)) + 1)
        resp_id = f"resp_{interview_id}_{qid}_r{round_num}"
        ctx = _extract_trusted_concept_context(interview_id, qid, state)
        return VoiceTurnBinding(
            interview_id=interview_id,
            question_id=qid,
            question_text=qtext,
            difficulty=difficulty,
            round_number=round_num,
            response_id=resp_id,
            concept_context=ctx,
        )

    async def submit_finalized_answer(self, req: VoiceSubmissionRequest) -> VoiceSubmissionResult:
        """Convert finalized/confirmed speech to UnifiedCandidateAnswer and resume LangGraph."""
        if req.finalization_source not in ("provider_final", "candidate_confirmed"):
            raise VoicePayloadError("Unconfirmed transcripts cannot be submitted for evaluation.")
        cleaned_transcript = req.transcript.strip()
        if not cleaned_transcript:
            raise VoicePayloadError("Finalized transcript must not be empty.")
        prev_state = await self._workflow.get_state(req.interview_id)
        if getattr(self._workflow, "_persistence", None) is None:
            active_qid = str((prev_state.get("current_question") or {}).get("question_id") or "").strip()
            if active_qid and req.question_id != active_qid:
                raise StaleQuestionError("Submitted question_id does not match active question.")
        prev_round = int(prev_state.get("current_round", 0))
        planned_rounds = max(8, int(prev_state.get("total_rounds", 8)))
        unified = UnifiedCandidateAnswer(
            session_id=req.interview_id,
            question_id=req.question_id,
            input_mode=req.input_mode,
            final_transcript_text=cleaned_transcript,
            is_finalized=True,
            was_manual_completion=req.was_manual_completion,
        )
        try:
            snap = await self._workflow.submit_answer(
                interview_id=req.interview_id,
                answer=unified,
                submission_id=req.submission_id,
            )
        except ValueError as exc:
            if "active question" in str(exc):
                raise StaleQuestionError("Submitted question_id does not match active question.") from exc
            raise
        return self._project_result(req, snap, prev_round=prev_round, planned_rounds=planned_rounds)

    def _project_result(
        self,
        req: VoiceSubmissionRequest,
        snap: dict[str, Any],
        *,
        prev_round: int,
        planned_rounds: int,
    ) -> VoiceSubmissionResult:
        new_round = int(snap.get("current_round", prev_round))
        consumed = bool(snap.get("consumed_scored_round", new_round > prev_round))
        prompt = snap.get("prompt") or {}
        expl_val = prompt.get("decision_explanation") or snap.get("decision_explanation")
        expl = (
            str(
                expl_val.get("explanation")
                or expl_val.get("candidate_message")
                or expl_val.get("summary")
                or ""
            )
            if isinstance(expl_val, dict)
            else str(expl_val or "")
        )
        feedback = build_candidate_safe_feedback(snap, consumed=consumed)
        is_done = bool(snap.get("is_completed"))
        cq = (prompt.get("candidate_question") or {}) if not is_done else {}
        next_qid = str(cq["question_id"]) if cq.get("question_id") else None
        next_qtext = str(cq["question_text"]) if cq.get("question_text") else None
        next_diff = str(cq.get("difficulty", "medium")) if next_qtext else None
        next_round = int(prompt.get("round_number", new_round + 1)) if next_qtext else None
        resp_id = f"resp_{req.interview_id}_{req.submission_id}"
        now_iso = _utc_iso()
        accepted = ServerSubmissionAcceptedEvent(
            interview_id=req.interview_id, recording_id=req.recording_id, question_id=req.question_id,
            submission_id=req.submission_id, consumed_scored_round=consumed, completed_scored_rounds=new_round, timestamp=now_iso,
        )
        resp_ev = ServerInterviewResponseEvent(
            interview_id=req.interview_id, question_id=next_qid, submission_id=req.submission_id, response_id=resp_id,
            interview_status="completed" if is_done else "in_progress", candidate_safe_feedback=feedback,
            adaptive_decision_explanation=expl, next_question_text=next_qtext, difficulty=next_diff,
            round_number=next_round, completed_scored_rounds=new_round, planned_rounds=planned_rounds,
            is_completed=is_done, timestamp=now_iso,
        )
        comp_ev = ServerInterviewCompletedEvent(
            interview_id=req.interview_id, submission_id=req.submission_id,
            completed_scored_rounds=new_round, planned_rounds=planned_rounds, timestamp=now_iso,
        ) if is_done else None
        tts_req = self._build_tts_prompt(req, resp_id=resp_id, is_done=is_done, feedback=feedback, next_qtext=next_qtext)
        return VoiceSubmissionResult(accepted_event=accepted, response_event=resp_ev, completed_event=comp_ev, approved_tts_response=tts_req)

    def _build_tts_prompt(
        self, req: VoiceSubmissionRequest, *, resp_id: str, is_done: bool, feedback: str, next_qtext: str | None
    ) -> ApprovedInterviewerResponse | None:
        if req.input_mode != AnswerInputMode.VOICE_TO_VOICE or self._synthesis is None:
            return None
        fb = feedback.strip()
        if is_done:
            text = f"{fb} Thank you. Your interview is now complete." if fb else "Thank you. Your interview is now complete."
            return ApprovedInterviewerResponse(
                interview_id=req.interview_id, response_id=resp_id, response_kind="completion",
                text=text, recording_id=req.recording_id,
            )
        if next_qtext:
            qtext = next_qtext.strip()
            text = f"{fb} Next question: {qtext}" if fb else qtext
            return ApprovedInterviewerResponse(
                interview_id=req.interview_id, response_id=resp_id, response_kind="question",
                text=text, recording_id=req.recording_id,
            )
        return ApprovedInterviewerResponse(
            interview_id=req.interview_id, response_id=resp_id, response_kind="redirection",
            text=fb or "Answer processed.", recording_id=req.recording_id,
        )

    async def synthesize_if_enabled(self, approved: ApprovedInterviewerResponse | None) -> VoiceSynthesisOutcome | None:
        """Synthesize approved interviewer text outside any database or submission lock."""
        if approved is None or self._synthesis is None:
            return None
        return await self._synthesis.synthesize_response(approved)
