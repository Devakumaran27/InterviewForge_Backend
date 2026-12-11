"""Offline unit tests for Phase 6.4 InterviewQuestionGenerator."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ai.core.question_generator import (
    InterviewQuestionGenerator,
    is_duplicate_question,
)
from app.ai.llm.exceptions import LLMResponseValidationError
from app.schemas.core_ai import (
    CandidateQuestion,
    LLMQuestionFormulationOutput,
    QuestionGenerationRequest,
)
from app.schemas.llm import LLMGenerationPurpose, LLMProviderName, LLMStructuredResponse
from app.schemas.question import DifficultyLevel
from app.schemas.retrieval import (
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalResult,
    RetrievalContext,
    RetrievedQuestion,
)


def _rq(
    qid: str = "q_rag_001",
    *,
    text: str = "Explain how chunking strategy affects RAG retrieval precision.",
    difficulty: DifficultyLevel = "easy",
    domain: str = "rag_vector_db",
    skill: str = "rag",
    concepts: list[str] | None = None,
    ref_answer: str = "Smaller semantic chunks improve precision while preserving context overlap.",
) -> RetrievedQuestion:
    return RetrievedQuestion(
        question_id=qid,
        chunk_id=f"chunk_{qid}",
        document_id=f"doc_{qid}",
        title="RAG Chunking",
        question_text=text,
        reference_answer=ref_answer,
        expected_concepts=concepts or ["chunking", "precision", "overlap"],
        follow_up_hints=[],
        domain=domain,
        skill=skill,
        difficulty=difficulty,
        role_tags=["Generative AI Developer"],
        review_status="verified_open_source",
        similarity=0.88,
    )


def _retrieval_result(questions: list[RetrievedQuestion]) -> RetrievalResult:
    return RetrievalResult(
        status="completed" if questions else "empty",
        execution_mode="offline_mocked",
        retrieval_purpose="internal_assessment",
        query=RetrievalQuery(
            query_text="rag rag_vector_db easy",
            query_text_hash="0" * 64,
            retrieval_purpose="internal_assessment",
        ),
        questions=questions,
        context=RetrievalContext(
            retrieval_purpose="internal_assessment",
            context_text="",
            estimated_tokens=0,
            token_budget=2048,
            included_count=len(questions),
            is_empty=not bool(questions),
        ),
        metrics=RetrievalMetrics(
            query_embedding_duration_ms=1.0,
            cache_hit=True,
            external_api_requests=0,
            db_search_duration_ms=1.0,
            context_build_duration_ms=0.5,
            total_duration_ms=2.5,
            requested_top_k=5,
            returned_count=len(questions),
            applied_filters={},
        ),
    )


def _req(**overrides: object) -> QuestionGenerationRequest:
    base: dict[str, object] = {
        "interview_id": "int-001",
        "competency_id": "comp_rag",
        "skill": "rag",
        "domain": "rag_vector_db",
        "seniority": "easy",
        "difficulty": "easy",
        "round_number": 1,
        "asked_question_ids": [],
        "previous_question_texts": [],
        "use_llm_formulation": False,
    }
    base.update(overrides)
    return QuestionGenerationRequest.model_validate(base)


def test_retrieval_selection_rubric_linkage_and_candidate_projection() -> None:
    retrieval = MagicMock()
    retrieval.retrieve = AsyncMock(return_value=_retrieval_result([_rq("q_rag_001")]))

    async def _rubric(qid: str) -> str | None:
        return "rub_rag_001" if qid == "q_rag_001" else None

    gen = InterviewQuestionGenerator(retrieval_service=retrieval, rubric_resolver=_rubric)
    internal = asyncio.run(gen.generate(_req(), conn=MagicMock()))

    assert internal.generation_method == "retrieval_selected"
    assert internal.rubric_id == "rub_rag_001"
    assert internal.reference_answer is not None

    req_arg = retrieval.retrieve.call_args.args[0]
    assert req_arg.retrieval_purpose == "internal_assessment"
    assert req_arg.filters.domain == "rag_vector_db"
    assert req_arg.filters.difficulty == "easy"

    candidate = internal.to_candidate_question(round_number=1)
    assert isinstance(candidate, CandidateQuestion)
    dumped = candidate.model_dump()
    assert "reference_answer" not in dumped
    assert "rubric_id" not in dumped
    assert "expected_concepts" not in dumped


def test_duplicate_exclusion_and_invalid_rubric_rejection() -> None:
    q1 = _rq("q_1", text="Explain RAG chunking.")
    q2 = _rq("q_2", text="  explain   rag chunking. ")
    q3 = _rq("q_3", text="How do vector indexes accelerate similarity search?")
    q4 = _rq("q_4", text="What is cosine similarity in pgvector?")

    assert is_duplicate_question(
        question_id=None,
        question_text="  EXPLAIN   rag   CHUNKING. ",
        asked_question_ids=[],
        previous_question_texts=["Explain RAG chunking."],
    )

    retrieval = MagicMock()
    retrieval.retrieve = AsyncMock(return_value=_retrieval_result([q1, q2, q3, q4]))

    async def _rubric(qid: str) -> str | None:
        return "rub_4" if qid == "q_4" else None

    gen = InterviewQuestionGenerator(retrieval_service=retrieval, rubric_resolver=_rubric)
    res = asyncio.run(
        gen.generate(
            _req(asked_question_ids=["q_1"], previous_question_texts=["Explain RAG chunking."]),
            conn=MagicMock(),
        )
    )
    assert res.source_question_id == "q_4"
    assert res.rubric_id == "rub_4"


def test_difficulty_fallback_and_exhaustion() -> None:
    retrieval = MagicMock()
    retrieval.retrieve = AsyncMock(
        side_effect=[
            _retrieval_result([]),
            _retrieval_result([_rq("q_med", difficulty="medium")]),
        ]
    )

    async def _rubric(_qid: str) -> str | None:
        return "rub_med"

    gen = InterviewQuestionGenerator(retrieval_service=retrieval, rubric_resolver=_rubric)
    res = asyncio.run(gen.generate(_req(difficulty="easy"), conn=MagicMock()))
    assert res.difficulty == "medium"
    assert res.fallback_reason is not None and "medium" in res.fallback_reason

    retrieval_empty = MagicMock()
    retrieval_empty.retrieve = AsyncMock(return_value=_retrieval_result([]))
    gen_empty = InterviewQuestionGenerator(retrieval_service=retrieval_empty, rubric_resolver=_rubric)
    exhausted = asyncio.run(gen_empty.generate(_req(difficulty="easy"), conn=MagicMock()))
    assert exhausted.generation_method == "exhausted"
    assert exhausted.rubric_id is None


def test_llm_assisted_formulation_and_security_rejections() -> None:
    retrieval = MagicMock()
    retrieval.retrieve = AsyncMock(return_value=_retrieval_result([_rq("q_rag_001")]))

    async def _rubric(_qid: str) -> str | None:
        return "rub_rag_001"

    llm_ok = MagicMock()
    llm_ok.generate_structured_from_rendered_prompt = AsyncMock(
        return_value=LLMStructuredResponse(
            provider=LLMProviderName.MOCK,
            model="mock-offline-v1",
            parsed=LLMQuestionFormulationOutput(
                question_text="How does chunking and overlap impact RAG retrieval precision?",
                preserves_original_scope=True,
                target_concepts=["chunking", "precision"],
            ),
            raw_text="{}",
        )
    )
    gen = InterviewQuestionGenerator(
        retrieval_service=retrieval,
        rubric_resolver=_rubric,
        llm_service=llm_ok,
    )
    res = asyncio.run(gen.generate(_req(use_llm_formulation=True), conn=MagicMock()))
    assert res.generation_method == "llm_reformulated"
    assert res.source_question_id == "q_rag_001"
    assert res.rubric_id == "rub_rag_001"

    # Scope drift / unsafe reformulation falls back to original question
    llm_drift = MagicMock()
    llm_drift.generate_structured_from_rendered_prompt = AsyncMock(
        return_value=LLMStructuredResponse(
            provider=LLMProviderName.MOCK,
            model="mock-offline-v1",
            parsed=LLMQuestionFormulationOutput(
                question_text="Describe unrelated Kubernetes pod autoscaling policies.",
                preserves_original_scope=False,
                target_concepts=["kubernetes"],
            ),
            raw_text="{}",
        )
    )
    gen_drift = InterviewQuestionGenerator(
        retrieval_service=retrieval,
        rubric_resolver=_rubric,
        llm_service=llm_drift,
    )
    res_fallback = asyncio.run(gen_drift.generate(_req(use_llm_formulation=True), conn=MagicMock()))
    assert res_fallback.generation_method == "retrieval_selected"
    assert res_fallback.source_question_id == "q_rag_001"
    assert res_fallback.fallback_reason == "llm_reformulation_scope_mismatch"

    # Malformed structured output & retrieval failures propagate
    llm_bad = MagicMock()
    llm_bad.generate_structured_from_rendered_prompt = AsyncMock(
        side_effect=LLMResponseValidationError("Invalid JSON", provider="mock")
    )
    gen_bad = InterviewQuestionGenerator(
        retrieval_service=retrieval,
        rubric_resolver=_rubric,
        llm_service=llm_bad,
    )
    with pytest.raises(LLMResponseValidationError):
        asyncio.run(gen_bad.generate(_req(use_llm_formulation=True), conn=MagicMock()))
