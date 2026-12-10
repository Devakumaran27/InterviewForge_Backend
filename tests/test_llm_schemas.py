"""Unit tests for provider-independent LLM Pydantic schemas."""

import pytest
from pydantic import BaseModel, ValidationError

from app.schemas.llm import (
    LLMFinishReason,
    LLMGenerationPurpose,
    LLMMessage,
    LLMMessageRole,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMUsage,
)


class _SampleOutput(BaseModel):
    competency: str
    score: int


def test_llm_message_rejects_blank_and_extra_fields() -> None:
    msg = LLMMessage(role=LLMMessageRole.USER, content="Explain ACID properties.")
    assert msg.content == "Explain ACID properties."

    with pytest.raises(ValidationError):
        LLMMessage(role=LLMMessageRole.USER, content="   ")

    with pytest.raises(ValidationError):
        LLMMessage(role=LLMMessageRole.USER, content="hello", unknown="field")


def test_llm_request_and_structured_request_validation() -> None:
    req = LLMRequest(
        messages=[LLMMessage(role=LLMMessageRole.USER, content="Analyze JD")],
        system_instruction="  Be concise.  ",
        model="  gemini-3.5-flash-lite  ",
        purpose=LLMGenerationPurpose.JD_ANALYSIS,
    )
    assert req.system_instruction == "Be concise."
    assert req.model == "gemini-3.5-flash-lite"

    with pytest.raises(ValidationError):
        LLMRequest(messages=[])

    structured_model_req = LLMStructuredRequest(
        messages=[LLMMessage(role=LLMMessageRole.USER, content="Extract skill")],
        response_schema=_SampleOutput,
        schema_name="SampleOutput",
    )
    assert structured_model_req.response_schema is _SampleOutput

    with pytest.raises(ValidationError, match="response_schema"):
        LLMStructuredRequest(
            messages=[LLMMessage(role=LLMMessageRole.USER, content="Extract skill")],
            response_schema={},
        )


def test_llm_usage_preserves_none_for_missing_token_counts() -> None:
    usage = LLMUsage()
    assert usage.prompt_tokens is None
    assert usage.completion_tokens is None
    assert usage.total_tokens is None

    partial = LLMUsage(prompt_tokens=42)
    assert partial.prompt_tokens == 42
    assert partial.completion_tokens is None
    assert partial.total_tokens is None

    with pytest.raises(ValidationError):
        LLMUsage(prompt_tokens=-1)


def test_llm_responses_and_model_info() -> None:
    text_resp = LLMResponse(
        content="Structured explanation.",
        provider=LLMProviderName.MOCK,
        model="mock-offline-v1",
        finish_reason=LLMFinishReason.STOP,
    )
    assert text_resp.usage.total_tokens is None

    struct_resp = LLMStructuredResponse(
        parsed=_SampleOutput(competency="PostgreSQL", score=5),
        provider=LLMProviderName.MOCK,
        model="mock-offline-v1",
        finish_reason=LLMFinishReason.STOP,
    )
    assert isinstance(struct_resp.parsed, _SampleOutput)

    info = LLMModelInfo(
        provider=LLMProviderName.GEMINI,
        model="gemini-3.5-flash-lite",
        is_live_capable=False,
    )
    assert info.supports_structured_output is True
    assert info.is_live_capable is False
