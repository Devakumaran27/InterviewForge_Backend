"""Phase 10 Thin REST API routes for adaptive interviews."""

from __future__ import annotations

import hashlib
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Request, Response, status

from app.ai.security import PromptInjectionBlockedError, PromptInjectionDetector
from app.api.dependencies import (
    get_access_service,
    get_pdf_report_service,
    get_persistence_repos,
    get_workflow_service,
    require_candidate_session,
    require_hiring_manager_auth,
)
from app.api.routes.ownership import get_ownership_service
from app.services.ownership_service import OwnershipService
from app.api.errors import InterviewStateConflictError, ResourceNotFoundError
from app.config import get_settings
from app.schemas.core_ai import UnifiedCandidateAnswer
from app.schemas.interview import InterviewRecord, InterviewStatus
from app.schemas.llm_security import SecurityAction
from app.schemas.interview_api import (
    APIErrorResponse,
    CandidateQuestionPayload,
    CandidateTurnProjection,
    CreateInterviewRequest,
    CreateInterviewResponse,
    InterviewReportResponse,
    InterviewStatusResponse,
    StartInterviewResponse,
    SubmitAnswerRequest,
    SubmitAnswerResponse,
)
from app.services.interview_access_service import InterviewAccessService
from app.services.interview_recovery_service import (
    InterviewRecoveryService,
    PersistenceRepositories,
)
from app.services.interview_workflow_service import (
    InterviewWorkflowService,
    extract_candidate_safe_explanation,
)
from app.services.pdf_report_service import PDFReportService, safe_pdf_filename

router = APIRouter(
    prefix="/interviews",
    tags=["interviews"],
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
        503: {"model": APIErrorResponse},
    },
)


def _to_candidate_question(prompt: dict[str, Any] | None) -> CandidateQuestionPayload | None:
    if not prompt or not prompt.get("candidate_question"):
        return None
    cq = prompt["candidate_question"]
    return CandidateQuestionPayload(
        question_id=str(cq["question_id"]),
        question_text=str(cq["question_text"]),
        difficulty=str(cq.get("difficulty", "medium")),
        round_number=int(prompt.get("round_number", cq.get("round_number", 1))),
    )


def _extract_explanation_text(val: Any) -> str:
    text = extract_candidate_safe_explanation(val)
    if not text and isinstance(val, dict):
        dt = val.get("decision_type")
        return str(dt).strip() if isinstance(dt, str) else ""
    return text


def _build_create_response(
    record: InterviewRecord,
    seniority: Any,
    access_svc: InterviewAccessService,
) -> CreateInterviewResponse:
    token, ttl = access_svc.issue_session_token(record.interview_id)
    return CreateInterviewResponse(
        interview_id=record.interview_id,
        interview_status=record.interview_status,
        target_role=record.target_role,
        seniority=seniority,
        planned_rounds=record.planned_rounds,
        access_token=token,
        token_expires_in_seconds=ttl,
        created_at=record.created_at,
    )


async def _create_or_reuse_idempotent(
    body: CreateInterviewRequest,
    repos: PersistenceRepositories,
    access_svc: InterviewAccessService,
) -> CreateInterviewResponse:
    digest = hashlib.sha256(str(body.idempotency_key).encode("utf-8")).hexdigest()[:16]
    interview_id = f"int_{digest}"
    async with repos.interviews.acquire_interview_lock(interview_id):
        existing = await repos.interviews.get_interview(interview_id)
        if existing is not None:
            if existing.job_description != body.job_description or existing.planned_rounds != body.planned_rounds:
                raise InterviewStateConflictError("idempotency_key already used with a different interview payload.")
            return _build_create_response(existing, body.seniority, access_svc)
        record = await repos.interviews.create_interview(
            InterviewRecord(
                interview_id=interview_id,
                thread_id=interview_id,
                job_description=body.job_description,
                target_role=body.target_role,
                seniority=body.seniority,
                interview_status=InterviewStatus.CREATED,
                planned_rounds=body.planned_rounds,
            )
        )
        return _build_create_response(record, body.seniority, access_svc)


@router.post("", response_model=CreateInterviewResponse, status_code=status.HTTP_201_CREATED)
async def create_interview(
    body: CreateInterviewRequest,
    response: Response,
    _: None = Depends(require_hiring_manager_auth),
    repos: PersistenceRepositories = Depends(get_persistence_repos),
    access_svc: InterviewAccessService = Depends(get_access_service),
    ownership_svc: OwnershipService = Depends(get_ownership_service),
) -> CreateInterviewResponse:
    """Create a persistent interview session (ownership-managed when candidate_email is supplied)."""
    settings = get_settings()
    if body.planned_rounds > settings.interview_max_scored_rounds:
        raise ValueError(f"planned_rounds cannot exceed {settings.interview_max_scored_rounds}.")
    detector = PromptInjectionDetector(
        warn_threshold=settings.llm_security_warn_threshold,
        block_threshold=settings.llm_security_block_threshold,
    )
    scan = detector.scan(body.job_description, location="query")
    if scan.recommended_action == SecurityAction.BLOCK:
        raise PromptInjectionBlockedError("Job description contains disallowed prompt-injection instructions.")
    if body.candidate_email is not None or body.manager_email is not None:
        response.headers.update({"Cache-Control": "no-store", "Pragma": "no-cache"})
        return await ownership_svc.create_managed_interview(body, repos.interviews)
    if body.idempotency_key:
        return await _create_or_reuse_idempotent(body, repos, access_svc)

    interview_id = f"int_{uuid4().hex[:16]}"
    record = await repos.interviews.create_interview(
        InterviewRecord(
            interview_id=interview_id,
            thread_id=interview_id,
            job_description=body.job_description,
            target_role=body.target_role,
            seniority=body.seniority,
            interview_status=InterviewStatus.CREATED,
            planned_rounds=body.planned_rounds,
        )
    )
    return _build_create_response(record, body.seniority, access_svc)


@router.post("/{interview_id}/start", response_model=StartInterviewResponse)
async def start_interview(
    interview_id: str,
    _: str = Depends(require_candidate_session),
    repos: PersistenceRepositories = Depends(get_persistence_repos),
    workflow_svc: InterviewWorkflowService = Depends(get_workflow_service),
) -> StartInterviewResponse:
    """Start an interview session (idempotent on repeated calls) and return Q1."""
    async with repos.interviews.acquire_interview_lock(interview_id):
        record = await repos.interviews.get_interview(interview_id)
        if record is None:
            raise ResourceNotFoundError(f"Interview '{interview_id}' not found.")
        if record.interview_status == InterviewStatus.COMPLETED:
            raise InterviewStateConflictError("Interview is already completed.")

        state = await workflow_svc.get_state(interview_id)
        if state and state.get("current_question"):
            snap = await InterviewRecoveryService(workflow_svc.graph, repos).recover_interview(interview_id)
        else:
            snap = await workflow_svc.start_interview(
                interview_id=interview_id,
                job_description=record.job_description,
                target_role=record.target_role,
                total_rounds=record.planned_rounds,
                create_record=False,
            )
    current_q = _to_candidate_question(snap.get("prompt"))
    if snap.get("status") == InterviewStatus.QUESTIONS_EXHAUSTED.value:
        actual_status = InterviewStatus.QUESTIONS_EXHAUSTED
    elif current_q is None:
        raise RuntimeError("Interview initialization did not produce an active question.")
    else:
        actual_status = InterviewStatus.IN_PROGRESS
    return StartInterviewResponse(
        interview_id=interview_id,
        interview_status=actual_status,
        current_question=current_q,
        current_round=int(snap.get("current_round", 0)),
        planned_rounds=record.planned_rounds,
        candidate_safe_explanation=None,
    )


@router.post("/{interview_id}/answer", response_model=SubmitAnswerResponse)
async def submit_answer(
    interview_id: str,
    body: SubmitAnswerRequest,
    _: str = Depends(require_candidate_session),
    repos: PersistenceRepositories = Depends(get_persistence_repos),
    workflow_svc: InterviewWorkflowService = Depends(get_workflow_service),
) -> SubmitAnswerResponse:
    """Submit a finalized answer or transcript with durable idempotency."""
    record = await repos.interviews.get_interview(interview_id)
    if record is None:
        raise ResourceNotFoundError(f"Interview '{interview_id}' not found.")
    prev_round = record.completed_scored_rounds
    unified = UnifiedCandidateAnswer(
        session_id=interview_id,
        question_id=body.question_id,
        input_mode=body.input_mode,
        final_transcript_text=body.candidate_answer,
        is_finalized=body.is_finalized,
        was_manual_completion=body.was_manual_completion,
    )
    snap = await workflow_svc.submit_answer(
        interview_id=interview_id,
        answer=unified,
        submission_id=body.submission_id,
    )
    new_round = int(snap.get("current_round", prev_round))
    consumed = bool(snap.get("consumed_scored_round", new_round > prev_round))
    prompt = snap.get("prompt") or {}
    expl = _extract_explanation_text(prompt.get("decision_explanation") or snap.get("decision_explanation"))
    feedback = str(
        snap.get("candidate_safe_feedback")
        or prompt.get("redirect_message")
        or ("Your answer has been evaluated and recorded." if consumed else "Please address the current technical question.")
    )
    is_done = bool(snap.get("is_completed"))
    return SubmitAnswerResponse(
        interview_id=interview_id,
        submission_id=body.submission_id,
        interview_status=InterviewStatus.COMPLETED if is_done else InterviewStatus.IN_PROGRESS,
        consumed_scored_round=consumed,
        completed_scored_rounds=new_round,
        planned_rounds=record.planned_rounds,
        candidate_safe_feedback=feedback,
        adaptive_decision_explanation=expl,
        next_question=None if is_done else _to_candidate_question(prompt),
        is_completed=is_done,
    )


@router.get("/{interview_id}", response_model=InterviewStatusResponse)
async def get_interview_status(
    interview_id: str,
    _: str = Depends(require_candidate_session),
    repos: PersistenceRepositories = Depends(get_persistence_repos),
    workflow_svc: InterviewWorkflowService = Depends(get_workflow_service),
) -> InterviewStatusResponse:
    """Retrieve persistent interview state and candidate-safe history."""
    record = await repos.interviews.get_interview(interview_id)
    if record is None:
        raise ResourceNotFoundError(f"Interview '{interview_id}' not found.")
    current_q: CandidateQuestionPayload | None = None
    if record.interview_status != InterviewStatus.CREATED:
        snap = await InterviewRecoveryService(workflow_svc.graph, repos).recover_interview(interview_id)
        current_q = _to_candidate_question(snap.get("prompt"))
        record = await repos.interviews.get_interview(interview_id) or record
    turns = await repos.turns.get_conversation_history(interview_id)
    history = [
        CandidateTurnProjection(
            question_id=t.question_id,
            round_number=t.round_number,
            difficulty=t.difficulty,
            consumed_scored_round=t.consumed_scored_round,
            is_off_topic=t.is_off_topic,
            candidate_safe_explanation=extract_candidate_safe_explanation(t.candidate_safe_explanation),
        )
        for t in turns
    ]
    report = await repos.assessments.get_assessment_report(interview_id)
    return InterviewStatusResponse(
        interview_id=record.interview_id,
        target_role=record.target_role,
        interview_status=record.interview_status,
        current_question=current_q,
        current_difficulty=record.current_difficulty,
        completed_scored_rounds=record.completed_scored_rounds,
        planned_rounds=record.planned_rounds,
        conversation_history=history,
        is_completed=record.interview_status == InterviewStatus.COMPLETED,
        report_available=report is not None,
    )


@router.get("/{interview_id}/report", response_model=InterviewReportResponse)
async def get_interview_report(
    interview_id: str,
    _: str = Depends(require_candidate_session),
    repos: PersistenceRepositories = Depends(get_persistence_repos),
) -> InterviewReportResponse:
    """Retrieve persisted final assessment report for a completed interview."""
    record = await repos.interviews.get_interview(interview_id)
    if record is None:
        raise ResourceNotFoundError(f"Interview '{interview_id}' not found.")
    if record.interview_status != InterviewStatus.COMPLETED:
        raise InterviewStateConflictError("Final assessment report is not ready until the interview is completed.")
    report = await repos.assessments.get_assessment_report(interview_id)
    if report is None:
        raise InterviewStateConflictError("Final assessment report is not yet persisted.")
    return InterviewReportResponse(
        interview_id=record.interview_id,
        target_role=record.target_role,
        overall_score=report.overall_score,
        competency_breakdown=report.competency_breakdown,
        strengths=report.strengths,
        knowledge_gaps=report.knowledge_gaps,
        recommended_resources=report.recommended_resources,
        completed_scored_rounds=record.completed_scored_rounds,
        completion_status=report.completion_status,
    )


@router.get(
    "/{interview_id}/report/pdf",
    responses={
        200: {
            "description": "Downloadable A4 assessment PDF report.",
            "content": {"application/pdf": {}},
        }
    },
)
async def download_interview_report_pdf(
    interview_id: str,
    _: str = Depends(require_candidate_session),
    repos: PersistenceRepositories = Depends(get_persistence_repos),
    pdf_svc: PDFReportService = Depends(get_pdf_report_service),
) -> Response:
    """Generate and stream a candidate-safe A4 PDF assessment report."""
    record = await repos.interviews.get_interview(interview_id)
    if record is None:
        raise ResourceNotFoundError(f"Interview '{interview_id}' not found.")
    if record.interview_status != InterviewStatus.COMPLETED:
        raise InterviewStateConflictError("Final PDF report is not ready until the interview is completed.")
    report = await repos.assessments.get_assessment_report(interview_id)
    if report is None:
        raise InterviewStateConflictError("Final assessment report is not yet persisted.")
    turns = await repos.turns.get_conversation_history(interview_id)
    pdf_bytes = await pdf_svc.render_report_pdf(interview=record, report=report, turns=turns)
    filename = safe_pdf_filename(interview_id)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )
