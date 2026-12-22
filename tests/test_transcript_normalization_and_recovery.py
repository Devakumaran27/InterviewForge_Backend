"""Phase 16.6.8 regression tests for transcript normalization and multi-LLM fallback."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
import pytest

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.capabilities import ModelCapabilityDeclaration, ProviderCapabilityRegistry
from app.ai.llm.exceptions import LLMRequestBudgetExhaustedError, LLMTransientError
from app.ai.llm.retry_manager import RequestBudgetController
from app.ai.llm.router import MultiLLMRouter, RoutingPolicyConfig
from app.ai.speech.gemini_stt import GeminiStreamingSTTProvider
from app.ai.speech.streaming_events import ProviderEvent, ProviderEventType
from app.ai.speech.transcript_accumulator import TranscriptAccumulator
from app.config import Settings
from app.schemas.llm_quota import GenerationRequestBudget
from app.schemas.llm import (
    LLMMessage,
    LLMMessageRole,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMTaskType,
    LLMUsage,
)


def _stt_msg(interim: str | None = None, tx: str | None = None, finished: bool = False, turn_complete: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        voice_activity_detection_signal=None,
        voice_activity=None,
        go_away=None,
        server_content=SimpleNamespace(
            interim_input_transcription=SimpleNamespace(text=interim) if interim is not None else None,
            input_transcription=SimpleNamespace(text=tx, finished=finished) if tx is not None else None,
            turn_complete=turn_complete,
            interrupted=None,
        ),
    )


def test_provider_transcript_normalization_revisions_utterances_and_bounded_growth() -> None:
    """Test 1: Revised cumulative hypotheses, multi-utterance pauses, and repeated speech."""
    provider = GeminiStreamingSTTProvider(Settings())
    acc = TranscriptAccumulator()
    acc.reset("rec_norm_1")

    msgs = [
        _stt_msg(interim="How do conditional edges in a LangGraph"),
        _stt_msg(tx="How do conditional edges in a LangGraph StateGraph"),
        _stt_msg(tx="How do conditional edges in LangGraph StateGraph control routing?", finished=True),
        _stt_msg(turn_complete=True),
        _stt_msg(tx="They are very important.", finished=True),
    ]
    for m in msgs:
        for ev in provider._normalize_message(m):
            acc.apply_event(ev, recording_id="rec_norm_1")

    assert acc.current_text == "How do conditional edges in LangGraph StateGraph control routing? They are very important."
    assert len(acc.current_text) < 120

    acc2 = TranscriptAccumulator()
    acc2.reset("rec_norm_2")
    acc2.apply_event(ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="very", sequence=1), recording_id="rec_norm_2")
    acc2.apply_event(ProviderEvent(event_type=ProviderEventType.TRANSCRIPT_FRAGMENT, text="very", sequence=2), recording_id="rec_norm_2")
    assert acc2.current_text == "very very"


class _StubProvider(BaseLLMProvider):
    def __init__(self, pname: LLMProviderName, model: str, *, fail: bool = False) -> None:
        self._pname = pname
        self._model = model
        self._fail = fail

    @property
    def provider_name(self) -> LLMProviderName:
        return self._pname

    @property
    def model_name(self) -> str:
        return self._model

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        if self._fail:
            raise LLMTransientError("Upstream 503", provider=self._pname.value)
        return LLMResponse(content="ok", provider=self._pname, model=self._model, usage=LLMUsage(total_tokens=10))

    async def generate_structured(self, request: LLMStructuredRequest[object]) -> LLMStructuredResponse[object]:
        raise NotImplementedError

    def get_model_info(self, model: str | None = None) -> LLMModelInfo:
        return LLMModelInfo(provider=self._pname, model=model or self._model, max_context_tokens=8192)


def test_multi_provider_transient_fallback_capability_filtering_and_budget() -> None:
    """Test 2: Fallback from transient Gemini failure to eligible NVIDIA while filtering unverified Groq."""
    reg = ProviderCapabilityRegistry(register_defaults=False)
    for decl in (
        ModelCapabilityDeclaration(
            provider=LLMProviderName.GEMINI, model="gemini-3.5-flash-lite",
            supports_strict_json_schema=True, supports_json_object=True,
        ),
        ModelCapabilityDeclaration(
            provider=LLMProviderName.GROQ, model="openai/gpt-oss-20b",
            supports_strict_json_schema=False, supports_json_object=False,
        ),
        ModelCapabilityDeclaration(
            provider=LLMProviderName.NVIDIA, model="meta/llama-3.3-70b-instruct",
            supports_strict_json_schema=True, supports_json_object=True,
        ),
    ):
        reg.register(decl)
    budget = RequestBudgetController(GenerationRequestBudget(scope_id="test_16_6_8", max_requests=2))
    router = MultiLLMRouter(
        providers={
            LLMProviderName.GEMINI: _StubProvider(LLMProviderName.GEMINI, "gemini-3.5-flash-lite", fail=True),
            LLMProviderName.GROQ: _StubProvider(LLMProviderName.GROQ, "openai/gpt-oss-20b", fail=False),
            LLMProviderName.NVIDIA: _StubProvider(LLMProviderName.NVIDIA, "meta/llama-3.3-70b-instruct", fail=False),
        },
        budget_controller=budget,
        capability_registry=reg,
        policy=RoutingPolicyConfig(max_attempts_per_provider=1, max_total_attempts=4, initial_backoff_seconds=0.01),
    )
    req = LLMStructuredRequest(
        messages=[LLMMessage(role=LLMMessageRole.USER, content="Evaluate.")],
        task_type=LLMTaskType.GENERAL,
        response_schema={"type": "object"},
    )
    res = asyncio.run(
        router.execute(
            request_id="req_1",
            request=req,
            estimated_tokens=500,
            attempt_timeout_seconds=5.0,
            operation_fn=lambda p, _t: _call_p(p, req),
        )
    )
    assert res.provider == LLMProviderName.NVIDIA
    assert res.fallback_count == 1

    with pytest.raises(LLMRequestBudgetExhaustedError):
        asyncio.run(
            router.execute(
                request_id="req_2", request=req, estimated_tokens=500, attempt_timeout_seconds=5.0,
                operation_fn=lambda p, _t: _call_p(p, req),
            )
        )


async def _call_p(p: BaseLLMProvider, req: LLMRequest) -> tuple[LLMResponse, LLMUsage | None]:
    out = await p.generate_text(req)
    return out, out.usage
