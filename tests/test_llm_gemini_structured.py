"""Offline unit tests for GeminiLLMProvider & LLMService structured generation (Task 16)."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from app.ai.llm import (
    GeminiLLMProvider,
    LLMConfigurationError,
    LLMContentFilteredError,
    LLMInvalidJSONError,
    LLMLiveDisabledError,
    LLMProviderFactory,
    LLMPydanticValidationError,
    LLMRateLimitError,
    LLMSchemaUnsupportedError,
    LLMTimeoutError,
    LLMTransientError,
    LLMTruncatedResponseError,
)
from app.config import Settings
from app.schemas.llm import (
    LLMFinishReason,
    LLMGenerationPurpose,
    LLMMessage,
    LLMMessageRole,
    LLMProviderName,
    LLMRequest,
    LLMStructuredRequest,
)
from app.services.llm_service import LLMService

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=TEST_DB_URL, **kwargs)


class _StructuredEval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: StrictInt = Field(..., ge=0, le=100)
    next_action: Literal["advance", "probe_deeper"]


class _NestedBox(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    eval: _StructuredEval


def _make_sdk_response(
    *,
    text: str = '{"score": 90, "next_action": "advance"}',
    finish_reason: str = "STOP",
    with_usage: bool = True,
) -> Any:
    usage = (
        SimpleNamespace(
            prompt_token_count=20,
            candidates_token_count=10,
            total_token_count=30,
            cached_content_token_count=None,
            thoughts_token_count=None,
        )
        if with_usage
        else None
    )
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
                finish_reason=SimpleNamespace(name=finish_reason),
            )
        ],
        usage_metadata=usage,
        model_version="gemini-3.5-flash-lite",
        response_id="resp-struct-1",
        prompt_feedback=None,
    )


class _RecordingMockClient:
    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self.aio = SimpleNamespace(
            models=SimpleNamespace(generate_content=self._generate_content)
        )

    async def _generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._handler(kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result


def test_gemini_structured_generation_config_and_nested_parsing() -> None:
    async def _run() -> None:
        client = _RecordingMockClient(
            lambda _kw: _make_sdk_response(
                text='{"title": "DB Round", "eval": {"score": 88, "next_action": "probe_deeper"}}',
                with_usage=False,
            )
        )
        provider = GeminiLLMProvider(
            _make_settings(), mock_sdk_client=client, is_test_mock_client=True
        )
        req = LLMStructuredRequest(
            messages=[LLMMessage(role=LLMMessageRole.USER, content="Evaluate")],
            response_schema=_NestedBox,
        )
        resp = await provider.generate_structured(req)
        assert isinstance(resp.parsed, _NestedBox)
        assert resp.parsed.eval.score == 88
        assert resp.schema_name == "_NestedBox"
        assert resp.finish_reason == LLMFinishReason.STOP
        assert resp.usage.prompt_tokens is None
        assert resp.raw_text is None

        cfg = client.calls[0]["config"]
        assert cfg.response_mime_type == "application/json"
        assert cfg.response_json_schema is not None
        assert cfg.response_schema is None

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("sdk_resp", "expected_exc"),
    [
        (_make_sdk_response(text="{not valid json"), LLMInvalidJSONError),
        (_make_sdk_response(text='{"score": "90", "next_action": "advance"}'), LLMPydanticValidationError),
        (_make_sdk_response(text='{"score": 90, "next_action": "advance"}', finish_reason="SAFETY"), LLMContentFilteredError),
        # Even if partial text looks like JSON, MAX_TOKENS must be rejected
        (_make_sdk_response(text='{"score": 90, "next_action": "advance"}', finish_reason="MAX_TOKENS"), LLMTruncatedResponseError),
    ],
)
def test_gemini_structured_failure_classification_and_no_repair_calls(
    sdk_resp: Any, expected_exc: type[Exception]
) -> None:
    async def _run() -> None:
        client = _RecordingMockClient(lambda _kw: sdk_resp)
        provider = GeminiLLMProvider(
            _make_settings(), mock_sdk_client=client, is_test_mock_client=True
        )
        req = LLMStructuredRequest(
            messages=[LLMMessage(role=LLMMessageRole.USER, content="Evaluate")],
            response_schema=_StructuredEval,
        )
        with pytest.raises(expected_exc):
            await provider.generate_structured(req)
        assert len(client.calls) == 1  # No automatic JSON repair calls

    asyncio.run(_run())


def test_gemini_structured_errors_timeout_cancellation_and_concurrency() -> None:
    async def _run() -> None:
        for code, exc_cls in [(429, LLMRateLimitError), (503, LLMTransientError)]:
            def _raise(_kw: Any, c: int = code) -> None:
                raise genai_errors.APIError(
                    code=c,
                    response_json={"error": {"message": "Transient error"}},
                )

            p = GeminiLLMProvider(
                _make_settings(),
                mock_sdk_client=_RecordingMockClient(_raise),
                is_test_mock_client=True,
            )
            with pytest.raises(exc_cls):
                await p.generate_structured(
                    LLMStructuredRequest(
                        messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")],
                        response_schema=_StructuredEval,
                    )
                )

        async def _slow(_kw: Any) -> Any:
            await asyncio.sleep(0.3)
            return _make_sdk_response()

        timeout_p = GeminiLLMProvider(
            _make_settings(llm_timeout_seconds=0.04),
            mock_sdk_client=_RecordingMockClient(_slow),
            is_test_mock_client=True,
        )
        with pytest.raises(LLMTimeoutError):
            await timeout_p.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")],
                    response_schema=_StructuredEval,
                )
            )

        # Shared concurrency across mixed text and structured calls
        in_flight = 0
        max_in_flight = 0

        async def _track(_kw: Any) -> Any:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.03)
            in_flight -= 1
            return _make_sdk_response()

        shared_p = GeminiLLMProvider(
            _make_settings(llm_max_concurrency=2),
            mock_sdk_client=_RecordingMockClient(_track),
            is_test_mock_client=True,
        )
        await asyncio.gather(
            shared_p.generate_text(
                LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="t1")])
            ),
            shared_p.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="s1")],
                    response_schema=_StructuredEval,
                )
            ),
            shared_p.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="s2")],
                    response_schema=_StructuredEval,
                )
            ),
        )
        assert max_in_flight <= 2

        # Cancellation propagation
        cancel_p = GeminiLLMProvider(
            _make_settings(llm_timeout_seconds=5.0),
            mock_sdk_client=_RecordingMockClient(_slow),
            is_test_mock_client=True,
        )
        task = asyncio.create_task(
            cancel_p.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="cancel")],
                    response_schema=_StructuredEval,
                )
            )
        )
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())


def test_gemini_structured_hardened_live_gate_and_llm_service_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def _run() -> None:
        caplog.set_level(logging.INFO, logger="app.services.llm_service")

        # Even with is_test_mock_client=True, setting llm_live_enabled=True blocks mock bypass
        blocked = GeminiLLMProvider(
            _make_settings(llm_live_enabled=True),
            mock_sdk_client=_RecordingMockClient(lambda _kw: _make_sdk_response()),
            is_test_mock_client=True,
        )
        with pytest.raises(LLMLiveDisabledError):
            await blocked.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="hi")],
                    response_schema=_StructuredEval,
                )
            )

        # LLMService structured integration with safe logging
        client = _RecordingMockClient(lambda _kw: _make_sdk_response())
        factory = LLMProviderFactory()
        factory.register_provider(
            LLMProviderName.GEMINI,
            lambda s: GeminiLLMProvider(
                s, mock_sdk_client=client, is_test_mock_client=True
            ),
        )
        async with LLMService(_make_settings(llm_provider="gemini"), factory=factory) as svc:
            resp = await svc.generate_structured(
                LLMStructuredRequest(
                    messages=[
                        LLMMessage(
                            role=LLMMessageRole.USER,
                            content="Secret candidate answer " + "AIza" + "SySecretKey123456789012345678",
                        )
                    ],
                    response_schema=_StructuredEval,
                    purpose=LLMGenerationPurpose.ANSWER_EVALUATION,
                )
            )
            assert resp.parsed.score == 90
            assert svc.last_execution_metadata["schema_name"] == "_StructuredEval"
            assert svc.last_execution_metadata["validation_success"] is True

        assert svc.is_closed is True
        with pytest.raises(LLMConfigurationError):
            await svc.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="closed")],
                    response_schema=_StructuredEval,
                )
            )

        assert "AIzaSySecretKey" not in caplog.text
        assert "Secret candidate answer" not in caplog.text
        assert "_StructuredEval" in caplog.text

        # Dict schema rejected cleanly
        raw_p = GeminiLLMProvider(
            _make_settings(), mock_sdk_client=client, is_test_mock_client=True
        )
        with pytest.raises(LLMSchemaUnsupportedError):
            await raw_p.generate_structured(
                LLMStructuredRequest(
                    messages=[LLMMessage(role=LLMMessageRole.USER, content="dict")],
                    response_schema={"type": "object", "properties": {"a": {"type": "string"}}},
                )
            )

    asyncio.run(_run())
