"""Phase 5.9.0 regression tests for Phase 5.8 security evidence audit."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.ai.llm.base import BaseLLMProvider
from app.ai.rag.generation.context_projector import GroundedContextProjector, ProjectedBlock
from app.ai.rag.generation.source_registry import GroundingSourceRegistry
from app.config import Settings
from app.schemas.llm import LLMFinishReason, LLMModelInfo, LLMProviderName, LLMStructuredResponse, LLMUsage
from app.schemas.rag_generation import RAGGenerationPurpose, RAGGenerationRequest
from app.schemas.retrieval import (
    CandidateQuestionItem,
    RetrievalConfiguration,
    RetrievalContext,
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalResult,
)
from app.services.llm_service import LLMService
from app.services.rag_generation_service import RAGGenerationService


class _StubLLMProvider(BaseLLMProvider):
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    @property
    def provider_name(self) -> LLMProviderName:
        return LLMProviderName.MOCK

    @property
    def model_name(self) -> str:
        return "mock-offline-v1"

    async def generate_text(self, request):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    async def generate_structured(self, request):  # type: ignore[no-untyped-def]
        parsed = request.response_schema.model_validate(self._payload)
        return LLMStructuredResponse(
            provider=LLMProviderName.MOCK,
            model="mock-offline-v1",
            parsed=parsed,
            raw_text=json.dumps(self._payload),
            finish_reason=LLMFinishReason.STOP,
            usage=LLMUsage(total_tokens=120),
            latency_ms=1.0,
        )

    def get_model_info(self) -> LLMModelInfo:
        return LLMModelInfo(
            provider=LLMProviderName.MOCK,
            model="mock-offline-v1",
            supports_structured_output=True,
        )

    async def close(self) -> None:
        return None


def test_default_prompt_version_is_1_1_0_and_1_0_0_preserved() -> None:
    settings = Settings(
        database_url="postgresql://user:pass@localhost:5432/interviewforge",
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
    )
    ret = RetrievalResult(
        retrieval_purpose="candidate_question",
        status="completed",
        execution_mode="offline_mocked",
        query=RetrievalQuery(
            query_text="Python generators",
            query_text_hash="0" * 64,
            retrieval_purpose="candidate_question",
        ),
        context=RetrievalContext(retrieval_purpose="candidate_question", token_budget=2000),
        candidate_questions=[
            CandidateQuestionItem(
                question_id="q01",
                title="Generators",
                question_text="Explain Python generators.",
                domain="Python",
                skill="Python",
                difficulty="medium",
                similarity=0.92,
            )
        ],
        metrics=RetrievalMetrics(requested_top_k=3, total_duration_ms=1.0),
    )
    ret_svc = SimpleNamespace(
        token_counter=SimpleNamespace(count_tokens=lambda txt: max(1, len(txt) // 4)),
        config=RetrievalConfiguration(),
        retrieve=AsyncMock(return_value=ret),
    )
    payload = {
        "status": "grounded",
        "prompt_summary": "Explain generators [S1].",
        "claims": [{"claim_text": "Generators yield lazily.", "supporting_source_ids": ["S1"]}],
        "source_ids": ["S1"],
    }
    svc = RAGGenerationService(
        retrieval_service=ret_svc,  # type: ignore[arg-type]
        llm_service=LLMService(settings=settings, provider=_StubLLMProvider(payload)),
    )
    res = asyncio.run(
        svc.generate(
            RAGGenerationRequest(query="Explain Python generators."),
            purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
            conn=AsyncMock(),
        )
    )
    assert res.prompt_version == "1.1.0"
    assert svc._prompt_registry.exists("rag.candidate_question_context", "1.0.0") is True


def test_concurrent_requests_isolate_overlapping_s1_aliases() -> None:
    projector = GroundedContextProjector()

    def _blk(rec_id: str) -> ProjectedBlock:
        return ProjectedBlock(
            source_record_id=rec_id,
            document_id=f"doc-{rec_id}",
            chunk_id=f"chk-{rec_id}",
            document_type="question_document",
            visibility="candidate_safe",
            similarity=0.9,
            review_status="verified_open_source",
            title=rec_id,
            approved_url=None,
            content_hash="a" * 64,
            block_body=f"Body for {rec_id}",
            safe_metadata={"skill": "Python"},
            source_alias="S1",
        )

    ctx_a, reg_a = projector.build_context(
        [_blk("reqA-q01")],
        purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
        token_budget=2000,
        prompt_version="1.1.0",
        request_id="req-a",
    )
    ctx_b, reg_b = projector.build_context(
        [_blk("reqB-q01")],
        purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
        token_budget=2000,
        prompt_version="1.1.0",
        request_id="req-b",
    )
    assert isinstance(reg_a, GroundingSourceRegistry) and isinstance(reg_b, GroundingSourceRegistry)
    assert reg_a.request_id == "req-a" and reg_b.request_id == "req-b"
    assert reg_a.get("S1").source_record_id == "reqA-q01"  # type: ignore[union-attr]
    assert reg_b.get("S1").source_record_id == "reqB-q01"  # type: ignore[union-attr]
    assert ctx_a.context_fingerprint != ctx_b.context_fingerprint
