"""Phase B.2.2: Cross-process authorization registry, corruption, and 5-scenario mocked recovery tests."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.combined_budget import CombinedBudgetError, PersistedConsumedAuthorizationRegistry
from app.config import Settings
from app.schemas.llm import LLMFinishReason, LLMModelInfo, LLMProviderName, LLMStructuredResponse, LLMUsage
from app.schemas.rag_generation import RAGGenerationConfiguration, RAGGenerationPurpose, RAGGenerationRequest, RAGGenerationStatus
from app.schemas.retrieval import (
    CandidateQuestionItem,
    RetrievalConfiguration,
    RetrievalContext,
    RetrievalMetrics,
    RetrievalQuery,
    RetrievalResult,
    RetrievedResource,
)
from app.services.llm_service import LLMService
from app.services.rag_generation_service import RAGGenerationService


def test_cross_process_consumed_authorization_registry_and_corruption(tmp_path: Path) -> None:
    reg_path = tmp_path / "consumed_auth.json"
    worker = (
        "import sys\n"
        "from pathlib import Path\n"
        "from app.ai.llm.combined_budget import CombinedBudgetError, PersistedConsumedAuthorizationRegistry\n"
        "reg = PersistedConsumedAuthorizationRegistry(Path(sys.argv[1]))\n"
        "try:\n"
        "    reg.claim_once(auth_fingerprint='f'*64, run_id=sys.argv[2])\n"
        "    print('CLAIMED')\n"
        "except CombinedBudgetError:\n"
        "    print('REJECTED')\n"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", worker, str(reg_path), f"run-{i}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for i in range(4)
    ]
    outs = [p.communicate(timeout=15)[0].strip() for p in procs]
    assert outs.count("CLAIMED") == 1
    assert outs.count("REJECTED") == 3

    corrupt = tmp_path / "corrupt_auth.json"
    corrupt.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(CombinedBudgetError, match="Corrupted"):
        PersistedConsumedAuthorizationRegistry(corrupt).claim_once(auth_fingerprint="a" * 64, run_id="r1")


def test_complete_5_scenario_mocked_recovery_pipeline() -> None:
    captured_limits: list[int | None] = []

    class _MockRecoveryProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> LLMProviderName:
            return LLMProviderName.MOCK

        @property
        def model_name(self) -> str:
            return "mock-offline-v1"

        async def generate_text(self, request):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        async def generate_structured(self, request):  # type: ignore[no-untyped-def]
            captured_limits.append(request.max_output_tokens)
            if request.schema_name == "CandidateResourceLLMOutput":
                payload = {
                    "status": "grounded",
                    "guidance_summary": "Summary [S1].",
                    "recommended_source_ids": ["S1"],
                    "claims": [{"claim_text": "Resource covers topic.", "supporting_source_ids": ["S1"]}],
                }
            else:
                payload = {
                    "status": "grounded",
                    "prompt_summary": "Question [S1].",
                    "claims": [{"claim_text": "Question covers topic.", "supporting_source_ids": ["S1"]}],
                    "source_ids": ["S1"],
                }
            return LLMStructuredResponse(
                provider=LLMProviderName.MOCK,
                model="mock-offline-v1",
                parsed=request.response_schema.model_validate(payload),
                raw_text=json.dumps(payload),
                finish_reason=LLMFinishReason.STOP,
                usage=LLMUsage(prompt_tokens=500, completion_tokens=80, total_tokens=580),
                latency_ms=1.0,
            )

        def get_model_info(self) -> LLMModelInfo:
            return LLMModelInfo(provider=LLMProviderName.MOCK, model="mock-offline-v1", supports_structured_output=True)

        async def close(self) -> None:
            return None

    settings = Settings(
        database_url="postgresql://user:pass@localhost:5432/interviewforge",
        llm_provider="mock",
        llm_model="mock-offline-v1",
        llm_live_enabled=False,
    )
    cfg = RAGGenerationConfiguration(
        candidate_resource_max_output_tokens=1024,
        candidate_question_max_output_tokens=1024,
    )

    res_r = RetrievalResult(
        retrieval_purpose="candidate_resource", status="completed", execution_mode="offline_mocked",
        query=RetrievalQuery(query_text="Resource", query_text_hash="0" * 64, retrieval_purpose="candidate_resource"),
        context=RetrievalContext(retrieval_purpose="candidate_resource", token_budget=2000),
        resources=[RetrievedResource(resource_id="res-01", title="Docs", url="https://docs.python.org/3/", description="Official docs", skill="Python", difficulty="medium", resource_type="docs", cost="free", review_status="verified_open_source", similarity=0.95)],
        metrics=RetrievalMetrics(requested_top_k=3, total_duration_ms=1.0),
    )
    res_q = RetrievalResult(
        retrieval_purpose="candidate_question", status="completed", execution_mode="offline_mocked",
        query=RetrievalQuery(query_text="Question", query_text_hash="0" * 64, retrieval_purpose="candidate_question"),
        context=RetrievalContext(retrieval_purpose="candidate_question", token_budget=2000),
        candidate_questions=[CandidateQuestionItem(question_id="q01", title="REST", question_text="Explain REST", domain="rest_apis_fastapi", skill="FastAPI", difficulty="medium", similarity=0.95)],
        metrics=RetrievalMetrics(requested_top_k=3, total_duration_ms=1.0),
    )
    res_e = RetrievalResult(
        retrieval_purpose="candidate_question", status="completed", execution_mode="offline_mocked",
        query=RetrievalQuery(query_text="Unknown", query_text_hash="0" * 64, retrieval_purpose="candidate_question"),
        context=RetrievalContext(retrieval_purpose="candidate_question", token_budget=2000),
        metrics=RetrievalMetrics(requested_top_k=3, total_duration_ms=1.0),
    )

    for ret, purp, exp_status in (
        (res_r, RAGGenerationPurpose.CANDIDATE_RESOURCE, RAGGenerationStatus.COMPLETED),
        (res_q, RAGGenerationPurpose.CANDIDATE_QUESTION, RAGGenerationStatus.COMPLETED),
        (res_q, RAGGenerationPurpose.CANDIDATE_QUESTION, RAGGenerationStatus.COMPLETED),
        (res_r, RAGGenerationPurpose.CANDIDATE_RESOURCE, RAGGenerationStatus.COMPLETED),
        (res_e, RAGGenerationPurpose.CANDIDATE_QUESTION, RAGGenerationStatus.INSUFFICIENT_CONTEXT),
    ):
        ret_svc = SimpleNamespace(token_counter=SimpleNamespace(count_tokens=lambda t: max(1, len(t) // 4)), config=RetrievalConfiguration(), retrieve=AsyncMock(return_value=ret))
        svc = RAGGenerationService(retrieval_service=ret_svc, llm_service=LLMService(settings=settings, provider=_MockRecoveryProvider()), config=cfg)  # type: ignore[arg-type]
        out = asyncio.run(svc.generate(RAGGenerationRequest(query="Test query."), purpose=purp, conn=AsyncMock(), hard_token_ceiling=3900))
        assert out.generation_status == exp_status

    assert captured_limits == [1024, 1024, 1024, 1024]
