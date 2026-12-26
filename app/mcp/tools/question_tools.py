"""MCP tools for question retrieval and duplicate detection (Phases 7.3 & 7.6)."""

from __future__ import annotations

import logging
from typing import Any

from app.ai.core.question_generator import is_duplicate_question, normalize_question_text
from app.ai.rag.data_validator import validate_question_quality
from app.ai.security.exceptions import PromptInjectionBlockedError
from app.mcp.dependencies import ConnectionContextFn, MCPDependencies, default_db_connection
from app.schemas.llm_security import SecurityAction
from app.schemas.mcp_tools import (
    CheckDuplicateQuestionInput,
    CheckDuplicateQuestionOutput,
    QuestionCandidateItem,
    SearchQuestionsInput,
    SearchQuestionsOutput,
)
from app.schemas.retrieval import RetrievalFilters, RetrievalRequest
from app.schemas.taxonomy import normalize_identifier


async def _project_question_items(
    questions: list[Any],
    req: SearchQuestionsInput,
    deps: MCPDependencies,
) -> list[QuestionCandidateItem]:
    items: list[QuestionCandidateItem] = []
    for q in questions:
        if is_duplicate_question(
            question_id=q.question_id,
            question_text=q.question_text,
            asked_question_ids=req.excluded_question_ids,
            previous_question_texts=[],
        ):
            continue
        if not validate_question_quality(
            q.question_text, reference_answer=getattr(q, "reference_answer", "") or ""
        )[0]:
            continue
        rubric_id: str | None = None
        if deps.rubric_lookup is not None:
            rubric_row = await deps.rubric_lookup(q.question_id, None)
            if rubric_row is not None:
                rubric_id = str(rubric_row.get("rubric_id"))
        items.append(
            QuestionCandidateItem(
                question_id=q.question_id,
                question_text=q.question_text,
                competency_or_domain=q.domain,
                skill=q.skill,
                difficulty=q.difficulty,
                rubric_id=rubric_id,
                similarity=q.similarity,
            )
        )
        if len(items) >= req.limit:
            break
    return items


logger = logging.getLogger(__name__)


class QuestionRetrievalFailedError(RuntimeError):
    """Raised when underlying RAG question retrieval fails due to an infrastructure error."""


def _build_search_retrieval_request(
    sec: Any,
    req: SearchQuestionsInput,
) -> RetrievalRequest:
    canonical_domain = normalize_identifier(sec.sanitized_domain) if sec.sanitized_domain else None
    skill = sec.sanitized_skill_focus or req.competency_or_skill
    return RetrievalRequest(
        retrieval_purpose="internal_assessment",
        target_skill=skill,
        difficulty=req.difficulty,
        knowledge_gap=sec.sanitized_query if req.target_concept else None,
        explicit_query=f"{req.competency_or_skill} {req.target_concept or ''}".strip(),
        filters=RetrievalFilters(
            domain=canonical_domain,
            skill=skill,
            difficulty=req.difficulty,
            document_type="question_document",
            excluded_question_ids=list(req.excluded_question_ids),
            top_k=req.limit,
        ),
    )


async def run_search_questions(
    request: SearchQuestionsInput,
    deps: MCPDependencies,
    *,
    conn_ctx: ConnectionContextFn = default_db_connection,
) -> SearchQuestionsOutput:
    """Retrieve relevant interview questions using the existing RAG RetrievalService."""
    req = (
        request
        if isinstance(request, SearchQuestionsInput)
        else SearchQuestionsInput.model_validate(request)
    )
    query_text = req.target_concept or req.competency_or_skill
    sec = deps.input_validator.validate(
        query=query_text,
        domain=req.domain,
        skill_focus=req.competency_or_skill,
        difficulty=req.difficulty,
    )
    if sec.action == SecurityAction.BLOCK:
        raise PromptInjectionBlockedError(
            "search_questions input rejected by security policy.",
            reason_code="mcp_search_questions_blocked",
            risk_score=sec.scan_result.risk_score,
        )

    retrieval_req = _build_search_retrieval_request(sec, req)
    async with conn_ctx() as conn:
        result = await deps.retrieval_service.retrieve(
            retrieval_req,
            conn=conn,
            provider=deps.embedding_provider,
            quota_manager=deps.embedding_quota_manager,
        )

    if result.status == "failed":
        logger.warning(
            "MCP search_questions retrieval failed | error_count=%d",
            len(result.errors),
        )
        raise QuestionRetrievalFailedError(
            "Question retrieval failed due to a backend retrieval error."
        )

    items = await _project_question_items(result.questions, req, deps)
    return SearchQuestionsOutput(
        status="completed" if items else "empty",
        questions=items,
        returned_count=len(items),
    )


def run_check_duplicate_question(
    request: CheckDuplicateQuestionInput,
) -> CheckDuplicateQuestionOutput:
    """Deterministically check whether a question duplicates session history."""
    req = (
        request
        if isinstance(request, CheckDuplicateQuestionInput)
        else CheckDuplicateQuestionInput.model_validate(request)
    )
    if req.question_id and req.question_id in set(req.asked_question_ids):
        return CheckDuplicateQuestionOutput(
            is_duplicate=True,
            reason_code="duplicate_question_id",
            matched_question_id=req.question_id,
        )
    if not normalize_question_text(req.question_text):
        return CheckDuplicateQuestionOutput(
            is_duplicate=True,
            reason_code="blank_question_text",
            matched_question_id=None,
        )
    if is_duplicate_question(
        question_id=req.question_id,
        question_text=req.question_text,
        asked_question_ids=req.asked_question_ids,
        previous_question_texts=req.previous_question_texts,
    ):
        return CheckDuplicateQuestionOutput(
            is_duplicate=True,
            reason_code="duplicate_normalized_text",
            matched_question_id=None,
        )
    return CheckDuplicateQuestionOutput(
        is_duplicate=False,
        reason_code="unique_question",
        matched_question_id=None,
    )
