"""Phase 5.9 Stage B.1: Output token budget, MAX_TOKENS usage preservation, and replay tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.combined_budget import CombinedBudgetError, PersistedConsumedAuthorizationRegistry
from app.ai.llm.exceptions import LLMTokenBudgetExceededError, LLMTruncatedResponseError
from app.ai.llm.providers.gemini import GeminiLLMProvider
from app.config import Settings
from app.schemas.llm import (
    LLMFinishReason,
    LLMGenerationPurpose,
    LLMMessage,
    LLMMessageRole,
    LLMModelInfo,
    LLMProviderName,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMUsage,
)
from app.schemas.rag_generation import (
    CandidateResourceLLMOutput,
    RAGGenerationConfiguration,
    RAGGenerationPurpose,
    RAGGenerationRequest,
    RAGGenerationStatus,
)
from app.schemas.retrieval import (
    RetrievalConfiguration,
    RetrievalContext,
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalResult,
    RetrievedResource,
)
from app.services.llm_service import LLMService
from app.services.rag_generation_service import RAGGenerationService


def _settings() -> Settings:
    return Settings(
        database_url="postgresql://user:pass@localhost:5432/interviewforge",
        gemini_api_key="AIzaSyFakeTestKeyForUnitTestsOnly1234567890",
        llm_provider="gemini",
        llm_model="gemini-3.5-flash-lite",
        llm_live_enabled=False,
        llm_max_retries=0,
    )


def test_max_tokens_preserves_usage_metadata_and_rejects_partial_or_complete_json() -> None:
    trunc_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                finish_reason="MAX_TOKENS",
                content=SimpleNamespace(parts=[SimpleNamespace(text='{"status":"grounded","guidance_summary":"cut')]),
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=1677,
            candidates_token_count=256,
            total_token_count=1933,
            cached_content_token_count=0,
            thoughts_token_count=0,
        ),
        model_version="gemini-3.5-flash-lite",
        response_id="resp-trunc-1",
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=AsyncMock(return_value=trunc_resp)))
    )
    prov = GeminiLLMProvider(
        settings=_settings(),
        mock_sdk_client=fake_client,
        is_test_mock_client=True,
    )
    req = LLMStructuredRequest(
        messages=[LLMMessage(role=LLMMessageRole.USER, content="Summarize resource.")],
        purpose=LLMGenerationPurpose.FEEDBACK_SYNTHESIS,
        response_schema=CandidateResourceLLMOutput,
        schema_name="CandidateResourceLLMOutput",
        max_output_tokens=256,
    )
    with pytest.raises(LLMTruncatedResponseError) as exc_info:
        asyncio.run(prov.generate_structured(req))

    assert exc_info.value.usage is not None
    assert exc_info.value.usage.prompt_tokens == 1677
    assert exc_info.value.usage.completion_tokens == 256
    assert exc_info.value.usage.total_tokens == 1933
    assert exc_info.value.finish_reason == "MAX_TOKENS"
    assert exc_info.value.request_id == "resp-trunc-1"
    assert fake_client.aio.models.generate_content.await_count == 1


def test_purpose_specific_output_budget_and_hard_token_ceiling() -> None:
    cfg = RAGGenerationConfiguration(
        candidate_resource_max_output_tokens=1024,
        candidate_question_max_output_tokens=1024,
    )
    assert cfg.resolve_output_token_budget(RAGGenerationPurpose.CANDIDATE_RESOURCE) == 1024
    assert cfg.resolve_output_token_budget(RAGGenerationPurpose.CANDIDATE_QUESTION) == 1024

    captured_max_output: list[int | None] = []

    class _CaptureProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> LLMProviderName:
            return LLMProviderName.MOCK

        @property
        def model_name(self) -> str:
            return "mock-offline-v1"

        async def generate_text(self, request):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        async def generate_structured(self, request):  # type: ignore[no-untyped-def]
            captured_max_output.append(request.max_output_tokens)
            payload = {
                "status": "grounded",
                "guidance_summary": "Summary [S1].",
                "recommended_source_ids": ["S1"],
                "claims": [{"claim_text": "Covers Python.", "supporting_source_ids": ["S1"]}],
            }
            return LLMStructuredResponse(
                provider=LLMProviderName.MOCK,
                model="mock-offline-v1",
                parsed=request.response_schema.model_validate(payload),
                raw_text=json.dumps(payload),
                finish_reason=LLMFinishReason.STOP,
                usage=LLMUsage(total_tokens=200),
                latency_ms=1.0,
            )

        def get_model_info(self) -> LLMModelInfo:
            return LLMModelInfo(provider=LLMProviderName.MOCK, model="mock-offline-v1", supports_structured_output=True)

        async def close(self) -> None:
            return None

    ret = RetrievalResult(
        retrieval_purpose="candidate_resource",
        status="completed",
        execution_mode="offline_mocked",
        query=RetrievalQuery(query_text="Python docs", query_text_hash="0" * 64, retrieval_purpose="candidate_resource"),
        context=RetrievalContext(retrieval_purpose="candidate_resource", token_budget=2000),
        resources=[
            RetrievedResource(
                resource_id="res-01",
                title="Python Docs",
                url="https://docs.python.org/3/",
                description="Official Python documentation.",
                skill="Python",
                difficulty="medium",
                resource_type="docs",
                cost="free",
                review_status="verified_open_source",
                similarity=0.95,
            )
        ],
        metrics=RetrievalMetrics(requested_top_k=3, total_duration_ms=1.0),
    )
    ret_svc = SimpleNamespace(
        token_counter=SimpleNamespace(count_tokens=lambda txt: max(1, len(txt) // 4)),
        config=RetrievalConfiguration(),
        retrieve=AsyncMock(return_value=ret),
    )
    mock_settings = Settings(
        database_url="postgresql://user:pass@localhost:5432/interviewforge",
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
    )
    svc = RAGGenerationService(
        retrieval_service=ret_svc,  # type: ignore[arg-type]
        llm_service=LLMService(settings=mock_settings, provider=_CaptureProvider()),
        config=cfg,
    )

    # Succeeds with 1024 output budget when hard ceiling is sufficient
    asyncio.run(
        svc.generate(
            RAGGenerationRequest(query="Summarize Python docs."),
            purpose=RAGGenerationPurpose.CANDIDATE_RESOURCE,
            conn=AsyncMock(),
            hard_token_ceiling=4000,
        )
    )
    assert captured_max_output == [1024]

    # Fails closed BEFORE provider dispatch if reserved tokens exceed hard ceiling
    with pytest.raises(LLMTokenBudgetExceededError):
        asyncio.run(
            svc.generate(
                RAGGenerationRequest(query="Summarize Python docs."),
                purpose=RAGGenerationPurpose.CANDIDATE_RESOURCE,
                conn=AsyncMock(),
                hard_token_ceiling=500,
            )
        )
    assert len(captured_max_output) == 1


def test_consumed_authorization_registry_prevents_replay(tmp_path: Path) -> None:
    reg = PersistedConsumedAuthorizationRegistry(tmp_path / "consumed.json")
    reg.claim_once(auth_fingerprint="f" * 64, run_id="run-1")
    with pytest.raises(CombinedBudgetError, match="replay rejected"):
        reg.claim_once(auth_fingerprint="f" * 64, run_id="run-2")
