"""Unit tests for RAGGenerationService orchestration, failure handling, and budgets."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from app.ai.llm import (
    GeminiLLMProvider,
    LLMLiveDisabledError,
    LLMProviderFactory,
    LLMPydanticValidationError,
    LLMQuotaWaitExceededError,
    LLMTimeoutError,
    OfflineMockLLMProvider,
)
from app.ai.rag.generation import (
    RAGAccessPolicyError,
    RAGGenerationError,
    RAGGroundingValidationError,
    TrustedPurposeAuthorization,
)
from app.config import Settings
from app.schemas.llm import LLMProviderName
from app.schemas.rag_generation import (
    CandidateQuestionLLMOutput,
    CandidateResourceLLMOutput,
    CandidateSafeGenerationResult,
    InternalGroundedGenerationResult,
    InternalGroundedLLMOutput,
    RAGGenerationConfiguration,
    RAGGenerationPurpose,
    RAGGenerationRequest,
    RAGGenerationStatus,
)
from app.schemas.retrieval import (
    CandidateQuestionItem,
    RetrievalConfiguration,
    RetrievalContext,
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalResult,
    RetrievedChunk,
    RetrievedQuestion,
    RetrievedResource,
)
from app.services.llm_service import LLMService
from app.services.rag_generation_service import RAGGenerationService

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=TEST_DB_URL, **kwargs)


def _make_chunk(
    record_id: str,
    *,
    doc_type: str = "question_document",
    visibility: str = "internal_assessment_only",
    similarity: float = 0.9,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chk_{record_id}",
        document_id=f"doc_{record_id}",
        source_record_id=record_id,
        document_type=doc_type,  # type: ignore[arg-type]
        title=f"Title {record_id}",
        domain="sql_postgresql",
        skill="PostgreSQL",
        difficulty="medium",
        review_status="requires_human_review",
        visibility=visibility,  # type: ignore[arg-type]
        similarity=similarity,
        cosine_distance=1.0 - similarity,
        token_count=40,
        embedding_model="gemini-embedding-001",
        embedding_dimensions=768,
    )


def _make_retrieval_result(
    *,
    purpose: str = "internal_assessment",
    status: str = "completed",
    questions: list[RetrievedQuestion] | None = None,
    candidate_questions: list[CandidateQuestionItem] | None = None,
    resources: list[RetrievedResource] | None = None,
    chunks: list[RetrievedChunk] | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        status=status,  # type: ignore[arg-type]
        execution_mode="offline_mocked",
        retrieval_purpose=purpose,  # type: ignore[arg-type]
        query=RetrievalQuery(
            query_text="Explain PostgreSQL indexes",
            query_text_hash="a" * 64,
            retrieval_purpose=purpose,  # type: ignore[arg-type]
        ),
        questions=questions or [],
        candidate_questions=candidate_questions or [],
        resources=resources or [],
        chunks=chunks or [],
        context=RetrievalContext(
            retrieval_purpose=purpose,  # type: ignore[arg-type]
            context_text="",
            estimated_tokens=0,
            token_budget=2048,
        ),
        metrics=RetrievalMetrics(requested_top_k=5, returned_count=len(chunks or [])),
    )


class _StubRetrievalService:
    def __init__(self, handler: Any) -> None:
        from app.ai.rag.token_counter import TokenCounter

        self.config = RetrievalConfiguration()
        self.token_counter = TokenCounter()
        self._handler = handler
        self.calls = 0

    async def retrieve(self, request: Any, **_kwargs: Any) -> RetrievalResult:
        self.calls += 1
        res = self._handler(request)
        if asyncio.iscoroutine(res):
            return await res
        return res


def test_service_internal_candidate_question_and_resource_success() -> None:
    async def _run() -> None:
        # Scenario A: Internal assessment
        q1 = RetrievedQuestion(
            question_id="qb_001",
            chunk_id="chk_qb_001",
            document_id="doc_qb_001",
            title="B-Tree Index",
            question_text="How does a B-Tree index work?",
            reference_answer="CANARY_REF_ANSWER_991",
            expected_concepts=["balanced tree"],
            domain="sql_postgresql",
            skill="PostgreSQL",
            difficulty="medium",
            review_status="requires_human_review",
            similarity=0.92,
        )
        ret_a = _StubRetrievalService(
            lambda _req: _make_retrieval_result(
                purpose="internal_assessment",
                questions=[q1],
                chunks=[_make_chunk("qb_001")],
            )
        )
        llm_a = LLMService(
            _make_settings(llm_provider="mock"),
            provider=OfflineMockLLMProvider(
                canned_structured={
                    "status": "grounded",
                    "answer": "B-Tree maintains sorted keys.",
                    "claims": [{"claim_text": "Sorted keys", "supporting_source_ids": ["S1"]}],
                    "source_ids": ["S1"],
                    "insufficient_evidence_reason": None,
                }
            ),
        )
        svc_a = RAGGenerationService(retrieval_service=ret_a, llm_service=llm_a)  # type: ignore[arg-type]
        res_a = await svc_a.generate(
            RAGGenerationRequest(query="Explain B-Tree indexes"),
            purpose=RAGGenerationPurpose.INTERNAL_ASSESSMENT,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
            authorization=TrustedPurposeAuthorization(caller_id="eval", allow_internal_assessment=True),
        )
        assert isinstance(res_a, InternalGroundedGenerationResult)
        assert res_a.generation_status == RAGGenerationStatus.COMPLETED
        assert res_a.validated_source_ids == ("S1",)

        # Scenario B: Candidate question
        cq1 = CandidateQuestionItem(
            question_id="qb_002",
            title="Joins",
            question_text="Compare INNER JOIN and LEFT JOIN.",
            domain="sql_postgresql",
            skill="PostgreSQL",
            difficulty="easy",
            similarity=0.88,
        )
        ret_b = _StubRetrievalService(
            lambda _req: _make_retrieval_result(
                purpose="candidate_question",
                candidate_questions=[cq1],
                chunks=[_make_chunk("qb_002")],
            )
        )
        llm_b = LLMService(
            _make_settings(llm_provider="mock"),
            provider=OfflineMockLLMProvider(
                canned_structured={
                    "status": "grounded",
                    "prompt_summary": "Compare INNER JOIN vs LEFT JOIN.",
                    "claims": [],
                    "source_ids": ["S1"],
                    "insufficient_evidence_reason": None,
                }
            ),
        )
        svc_b = RAGGenerationService(retrieval_service=ret_b, llm_service=llm_b)  # type: ignore[arg-type]
        res_b = await svc_b.generate(
            RAGGenerationRequest(query="SQL join practice question"),
            purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
        )
        assert isinstance(res_b, CandidateSafeGenerationResult)
        assert res_b.candidate_text == "Compare INNER JOIN vs LEFT JOIN."

        # Scenario C: Candidate resource (URL resolved from registry, not model)
        r1 = RetrievedResource(
            resource_id="res_001",
            title="PostgreSQL Official Docs",
            url="https://www.postgresql.org/docs/",
            skill="PostgreSQL",
            difficulty="medium",
            resource_type="documentation",
            cost="free",
            description="Official PostgreSQL reference.",
            review_status="requires_human_review",
            similarity=0.91,
        )
        ret_c = _StubRetrievalService(
            lambda _req: _make_retrieval_result(
                purpose="candidate_resource",
                resources=[r1],
                chunks=[
                    _make_chunk(
                        "res_001",
                        doc_type="resource_document",
                        visibility="candidate_safe",
                    )
                ],
            )
        )
        llm_c = LLMService(
            _make_settings(llm_provider="mock"),
            provider=OfflineMockLLMProvider(
                canned_structured={
                    "status": "grounded",
                    "guidance_summary": "Read the official PostgreSQL docs.",
                    "recommended_source_ids": ["S1"],
                    "claims": [],
                    "insufficient_evidence_reason": None,
                }
            ),
        )
        svc_c = RAGGenerationService(retrieval_service=ret_c, llm_service=llm_c)  # type: ignore[arg-type]
        res_c = await svc_c.generate(
            RAGGenerationRequest(query="PostgreSQL learning resources"),
            purpose=RAGGenerationPurpose.CANDIDATE_RESOURCE,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
        )
        assert isinstance(res_c, CandidateSafeGenerationResult)
        assert len(res_c.recommended_resources) == 1
        assert res_c.recommended_resources[0].url == "https://www.postgresql.org/docs/"

    asyncio.run(_run())


def test_service_empty_context_budget_reduction_and_failure_modes() -> None:
    async def _run() -> None:
        # Scenario D: Empty retrieval avoids LLM call completely
        ret_empty = _StubRetrievalService(
            lambda _req: _make_retrieval_result(purpose="candidate_question")
        )
        mock_llm = OfflineMockLLMProvider()
        svc_empty = RAGGenerationService(
            retrieval_service=ret_empty,  # type: ignore[arg-type]
            llm_service=LLMService(_make_settings(llm_provider="mock"), provider=mock_llm),
        )
        empty_res = await svc_empty.generate(
            RAGGenerationRequest(query="Unknown topic"),
            purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
            conn=SimpleNamespace(),  # type: ignore[arg-type]
        )
        assert empty_res.generation_status == RAGGenerationStatus.INSUFFICIENT_CONTEXT
        assert len(mock_llm.call_history) == 0

        # Scenario E: Restricted internal questions returned unexpectedly for candidate_question
        bad_ret = _StubRetrievalService(
            lambda _req: _make_retrieval_result(
                purpose="candidate_question",
                questions=[
                    RetrievedQuestion(
                        question_id="qb_999",
                        chunk_id="chk_qb_999",
                        document_id="doc_qb_999",
                        title="Restricted",
                        question_text="Secret",
                        reference_answer="CANARY_SECRET",
                        domain="python",
                        skill="Python",
                        difficulty="hard",
                        review_status="requires_human_review",
                        similarity=0.9,
                    )
                ],
            )
        )
        svc_bad = RAGGenerationService(
            retrieval_service=bad_ret,  # type: ignore[arg-type]
            llm_service=LLMService(_make_settings(llm_provider="mock"), provider=OfflineMockLLMProvider()),
        )
        with pytest.raises(RAGAccessPolicyError):
            await svc_bad.generate(
                RAGGenerationRequest(query="Python"),
                purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
                conn=SimpleNamespace(),  # type: ignore[arg-type]
            )

        # Scenario L / K: Fabricated / dropped citation rejected
        cq_list = [
            CandidateQuestionItem(
                question_id="qb_01",
                title="Q1",
                question_text="Question one " + ("word " * 40),
                domain="python",
                skill="Python",
                difficulty="easy",
                similarity=0.95,
            ),
            CandidateQuestionItem(
                question_id="qb_02",
                title="Q2",
                question_text="Question two " + ("word " * 40),
                domain="python",
                skill="Python",
                difficulty="easy",
                similarity=0.80,
            ),
        ]
        ret_two = _StubRetrievalService(
            lambda _req: _make_retrieval_result(
                purpose="candidate_question",
                candidate_questions=cq_list,
                chunks=[_make_chunk("qb_01", similarity=0.95), _make_chunk("qb_02", similarity=0.80)],
            )
        )
        # context_token_budget=128 fits S1 (~60 tokens) and drops S2; citing S2 must fail!
        svc_drop = RAGGenerationService(
            config=RAGGenerationConfiguration(context_token_budget=128),
            retrieval_service=ret_two,  # type: ignore[arg-type]
            llm_service=LLMService(
                _make_settings(llm_provider="mock"),
                provider=OfflineMockLLMProvider(
                    canned_structured={
                        "status": "grounded",
                        "prompt_summary": "Summary",
                        "claims": [],
                        "source_ids": ["S2"],
                        "insufficient_evidence_reason": None,
                    }
                ),
            ),
        )
        with pytest.raises(RAGGroundingValidationError, match="dropped"):
            await svc_drop.generate(
                RAGGenerationRequest(query="Python basics"),
                purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
                conn=SimpleNamespace(),  # type: ignore[arg-type]
            )

        # Scenario S/T/U/V/W: Timeouts, quota, live disabled, cancellation propagation
        async def _slow_ret(_req: Any) -> RetrievalResult:
            await asyncio.sleep(0.5)
            return _make_retrieval_result(purpose="candidate_question")

        svc_cancel = RAGGenerationService(
            retrieval_service=_StubRetrievalService(_slow_ret),  # type: ignore[arg-type]
            llm_service=LLMService(_make_settings(llm_provider="mock"), provider=OfflineMockLLMProvider()),
        )
        task = asyncio.create_task(
            svc_cancel.generate(
                RAGGenerationRequest(query="Cancel test"),
                purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
                conn=SimpleNamespace(),  # type: ignore[arg-type]
            )
        )
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Live disabled via GeminiLLMProvider
        svc_live_blocked = RAGGenerationService(
            retrieval_service=_StubRetrievalService(
                lambda _req: _make_retrieval_result(
                    purpose="candidate_question",
                    candidate_questions=[cq_list[0]],
                    chunks=[_make_chunk("qb_01")],
                )
            ),  # type: ignore[arg-type]
            llm_service=LLMService(
                _make_settings(llm_provider="gemini"),
                provider=GeminiLLMProvider(_make_settings(llm_live_enabled=False)),
            ),
        )
        with pytest.raises(LLMLiveDisabledError):
            await svc_live_blocked.generate(
                RAGGenerationRequest(query="Live blocked test"),
                purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
                conn=SimpleNamespace(),  # type: ignore[arg-type]
            )

    asyncio.run(_run())
