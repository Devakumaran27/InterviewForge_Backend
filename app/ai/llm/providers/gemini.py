"""Asynchronous Google Gemini LLM provider adapter (google-genai SDK)."""

from __future__ import annotations

import asyncio
import logging
import socket
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

_REAL_GENAI_CLIENT_CLS = genai.Client

from pydantic import BaseModel

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMContentFilteredError,
    LLMDailyQuotaExhaustedError,
    LLMEmptyResponseError,
    LLMLiveDisabledError,
    LLMModelNotFoundError,
    LLMPermissionError,
    LLMRateLimitError,
    LLMResponseValidationError,
    LLMSchemaUnsupportedError,
    LLMServiceError,
    LLMTimeoutError,
    LLMTransientError,
    LLMTruncatedResponseError,
)
from app.ai.llm.schema_adapter import GeminiSchemaAdapter
from app.ai.llm.structured_output import StructuredOutputParser
from app.config import Settings, get_settings
from app.schemas.llm import (
    LLMFinishReason,
    LLMMessageRole,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMUsage,
)

logger = logging.getLogger(__name__)

_SAFETY_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
    }
)
_RECITATION_FINISH_REASONS = frozenset({"RECITATION", "IMAGE_RECITATION"})
_ERROR_FINISH_REASONS = frozenset(
    {"MALFORMED_RESPONSE", "MALFORMED_FUNCTION_CALL", "OTHER", "UNEXPECTED_TOOL_CALL"}
)


class GeminiLLMProvider(BaseLLMProvider):
    """Asynchronous Google Gemini adapter conforming to BaseLLMProvider.

    Live network generation is fail-closed in Phase 5.3 until Phase 5.6
    generation quota management is implemented. Injected mock clients are
    accepted only when explicitly marked with ``is_test_mock_client=True``.
    """

    manages_own_concurrency: bool = True
    manages_own_timeout: bool = True

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        mock_sdk_client: Any | None = None,
        is_test_mock_client: bool = False,
        live_quota_authorized: bool = False,
        dispatch_guard: Any | None = None,
    ) -> None:
        self._dispatch_guard = dispatch_guard
        self._settings = settings or get_settings()
        configured_model = (model if model is not None else self._settings.llm_model).strip()
        if not configured_model:
            raise LLMConfigurationError(
                "Gemini model name must not be empty.",
                provider=LLMProviderName.GEMINI.value,
            )
        self._model = configured_model
        self._mock_sdk_client = mock_sdk_client
        self._is_test_mock_client = is_test_mock_client
        self._live_quota_authorized = live_quota_authorized
        self._client: Any | None = None
        self._owns_client: bool = mock_sdk_client is None
        self._closed: bool = False
        self._init_lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(self._settings.llm_max_concurrency)
        self._schema_adapter = GeminiSchemaAdapter()
        self._structured_parser = StructuredOutputParser()

    @property
    def provider_name(self) -> LLMProviderName:
        return LLMProviderName.GEMINI

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _is_offline_mock_execution(self) -> bool:
        # Require explicit test-mock opt-in, a non-real-SDK mock object, AND offline mode.
        return (
            self._mock_sdk_client is not None
            and self._is_test_mock_client is True
            and not isinstance(self._mock_sdk_client, _REAL_GENAI_CLIENT_CLS)
            and not self._settings.llm_live_enabled
        )

    def _ensure_not_closed(self) -> None:
        if self._closed:
            raise LLMConfigurationError(
                "GeminiLLMProvider has been closed and cannot accept new requests.",
                provider=LLMProviderName.GEMINI.value,
            )

    def _authorize_execution(self) -> None:
        """Enforce fail-closed live execution gates before any SDK call."""
        if self._is_offline_mock_execution():
            return
        if not self._settings.llm_live_enabled:
            raise LLMLiveDisabledError(
                "Live Gemini generation is disabled (LLM_LIVE_ENABLED=false).",
                provider=LLMProviderName.GEMINI.value,
            )
        if not self._live_quota_authorized:
            raise LLMLiveDisabledError(
                "Live Gemini generation is blocked until Phase 5.6 generation quota management is active.",
                provider=LLMProviderName.GEMINI.value,
            )
        if self._dispatch_guard is not None:
            self._dispatch_guard(self._model)

    async def _get_or_init_client(self, timeout_seconds: float) -> Any:
        if self._is_offline_mock_execution():
            return self._mock_sdk_client
        if self._client is not None:
            return self._client

        async with self._init_lock:
            self._ensure_not_closed()
            if self._client is not None:
                return self._client

            try:
                api_key = self._settings.require_gemini_api_key()
            except ValueError as exc:
                raise LLMAuthenticationError(
                    "GEMINI_API_KEY is missing or empty.",
                    provider=LLMProviderName.GEMINI.value,
                    status_code=401,
                ) from exc

            client: Any | None = None
            try:
                client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(
                        timeout=max(1, int(timeout_seconds * 1000)),
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
            except Exception as exc:
                if client is not None:
                    await self._close_client_instance(client)
                raise self._classify_exception(exc) from exc

            self._client = client
            return self._client

    def _build_sdk_inputs(
        self,
        request: LLMRequest,
        *,
        response_mime_type: str | None = None,
        response_json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, list[types.Content], types.GenerateContentConfig]:
        """Validate and convert LLMRequest into Gemini SDK contents and config."""
        if any(k in request.metadata for k in ("tools", "tool_choice", "functions")):
            raise LLMConfigurationError(
                "Tool calling is not supported in Phase 5.3/5.4.",
                provider=LLMProviderName.GEMINI.value,
            )

        target_model = (
            request.model.strip() if request.model is not None else self._model
        )
        if not target_model:
            raise LLMConfigurationError(
                "Requested Gemini model must not be blank.",
                provider=LLMProviderName.GEMINI.value,
            )

        contents: list[types.Content] = []
        for msg in request.messages:
            if msg.role == LLMMessageRole.USER:
                gemini_role = "user"
            elif msg.role == LLMMessageRole.ASSISTANT:
                gemini_role = "model"
            elif msg.role == LLMMessageRole.SYSTEM:
                raise LLMConfigurationError(
                    "System instructions must be passed via request.system_instruction, not in messages.",
                    provider=LLMProviderName.GEMINI.value,
                )
            else:
                raise LLMConfigurationError(
                    f"Unsupported message role '{msg.role}'.",
                    provider=LLMProviderName.GEMINI.value,
                )
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )

        temperature = (
            request.temperature
            if request.temperature is not None
            else self._settings.llm_temperature
        )
        max_output_tokens = (
            request.max_output_tokens
            if request.max_output_tokens is not None
            else self._settings.llm_max_output_tokens
        )
        config_kwargs: dict[str, Any] = {
            "system_instruction": request.system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if response_mime_type is not None:
            config_kwargs["response_mime_type"] = response_mime_type
        if response_json_schema is not None:
            # Mutually exclusive with response_schema per google-genai 3.7.0 docs.
            config_kwargs["response_json_schema"] = response_json_schema

        config = types.GenerateContentConfig(**config_kwargs)
        return target_model, contents, config

    async def _execute_sdk_generate(
        self,
        *,
        target_model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        timeout_seconds: float,
    ) -> tuple[Any, float]:
        client = await self._get_or_init_client(timeout_seconds)
        start = time.monotonic()
        try:
            async with self._semaphore:
                self._ensure_not_closed()
                sdk_response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=target_model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=timeout_seconds,
                )
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"Gemini generation timed out after {timeout_seconds:.1f}s.",
                provider=LLMProviderName.GEMINI.value,
            ) from exc
        except LLMServiceError:
            raise
        except Exception as exc:
            mapped = self._classify_exception(exc)
            self._log_sanitized_provider_error(exc, mapped)
            raise mapped from exc

        latency_ms = round((time.monotonic() - start) * 1000.0, 3)
        return sdk_response, latency_ms

    @staticmethod
    def _log_sanitized_provider_error(exc: Exception, mapped: LLMServiceError) -> None:
        status_code = getattr(mapped, "status_code", None) or getattr(exc, "code", None)
        logger.warning(
            "Gemini provider call failed | category=%s raw_exc=%s status_code=%s retryable=%s",
            type(mapped).__name__,
            type(exc).__name__,
            status_code if isinstance(status_code, int) else "none",
            bool(getattr(mapped, "retryable", False)),
        )

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        """Generate text asynchronously via Gemini SDK or explicit test mock."""
        self._ensure_not_closed()
        target_model, contents, config = self._build_sdk_inputs(request)
        self._authorize_execution()

        effective_timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self._settings.llm_timeout_seconds
        )
        sdk_response, latency_ms = await self._execute_sdk_generate(
            target_model=target_model,
            contents=contents,
            config=config,
            timeout_seconds=effective_timeout,
        )
        return self._map_response(
            sdk_response,
            requested_model=target_model,
            latency_ms=latency_ms,
        )

    async def generate_structured(
        self,
        request: LLMStructuredRequest,
        response_model: type[BaseModel] | None = None,
    ) -> LLMStructuredResponse:
        """Generate and strictly validate structured JSON against a trusted Pydantic model."""
        self._ensure_not_closed()
        target_schema = (
            response_model if response_model is not None else request.response_schema
        )
        if not (isinstance(target_schema, type) and issubclass(target_schema, BaseModel)):
            raise LLMSchemaUnsupportedError(
                "Gemini structured generation requires a trusted Pydantic BaseModel class.",
                provider=LLMProviderName.GEMINI.value,
            )

        adapted = self._schema_adapter.adapt_model(target_schema)
        target_model, contents, config = self._build_sdk_inputs(
            request,
            response_mime_type="application/json",
            response_json_schema=adapted.json_schema,
        )
        self._authorize_execution()

        effective_timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else self._settings.llm_timeout_seconds
        )
        sdk_response, latency_ms = await self._execute_sdk_generate(
            target_model=target_model,
            contents=contents,
            config=config,
            timeout_seconds=effective_timeout,
        )

        combined_text, finish_reason, finish_name, usage, actual_model, request_id = (
            self._extract_candidate_payload(
                sdk_response,
                requested_model=target_model,
                reject_truncated=True,
            )
        )
        parsed = self._structured_parser.parse(
            combined_text,
            target_schema,
            provider=LLMProviderName.GEMINI.value,
        )
        return LLMStructuredResponse(
            parsed=parsed,
            raw_text=None,
            provider=LLMProviderName.GEMINI,
            model=actual_model,
            requested_model=target_model,
            schema_name=adapted.schema_name,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
            request_id=request_id,
            raw_metadata={
                "finish_reason_raw": finish_name,
                "schema_strategy": adapted.strategy,
                "stripped_constraints": list(adapted.stripped_constraints),
                "offline_mock": self._is_offline_mock_execution(),
            },
        )

    def get_model_info(self) -> LLMModelInfo:
        return LLMModelInfo(
            provider=LLMProviderName.GEMINI,
            model=self._model,
            supports_structured_output=True,
            supports_system_instruction=True,
            is_live_capable=False,
            max_output_tokens=self._settings.llm_max_output_tokens,
        )

    async def close(self) -> None:
        """Idempotently release owned SDK client resources."""
        if self._closed:
            return
        self._closed = True
        client = self._client
        self._client = None
        if self._owns_client and client is not None:
            await self._close_client_instance(client)

    @staticmethod
    async def _close_client_instance(client: Any) -> None:
        aio = getattr(client, "aio", None)
        if aio is not None and callable(getattr(aio, "aclose", None)):
            await aio.aclose()
        elif callable(getattr(client, "aclose", None)):
            await client.aclose()
        elif callable(getattr(client, "close", None)):
            client.close()

    def _extract_candidate_payload(
        self,
        sdk_response: Any,
        *,
        requested_model: str,
        reject_truncated: bool = False,
    ) -> tuple[str, LLMFinishReason, str, LLMUsage, str, str | None]:
        prompt_feedback = getattr(sdk_response, "prompt_feedback", None)
        block_reason = getattr(prompt_feedback, "block_reason", None)
        if block_reason is not None:
            block_name = getattr(block_reason, "name", str(block_reason))
            if block_name and block_name != "BLOCKED_REASON_UNSPECIFIED":
                raise LLMContentFilteredError(
                    f"Gemini prompt was blocked ({block_name}).",
                    provider=LLMProviderName.GEMINI.value,
                )

        candidates = getattr(sdk_response, "candidates", None) or []
        if not candidates:
            raise LLMEmptyResponseError(
                "Gemini returned no candidates.",
                provider=LLMProviderName.GEMINI.value,
            )

        primary = candidates[0]
        raw_finish = getattr(primary, "finish_reason", None)
        finish_name = (
            getattr(raw_finish, "name", str(raw_finish))
            if raw_finish is not None
            else "FINISH_REASON_UNSPECIFIED"
        ).upper()
        finish_reason = self._map_finish_reason(finish_name)

        usage_meta = getattr(sdk_response, "usage_metadata", None)
        usage = LLMUsage(
            prompt_tokens=getattr(usage_meta, "prompt_token_count", None),
            completion_tokens=getattr(usage_meta, "candidates_token_count", None),
            total_tokens=getattr(usage_meta, "total_token_count", None),
            cached_input_tokens=getattr(
                usage_meta, "cached_content_token_count", None
            ),
            reasoning_tokens=getattr(usage_meta, "thoughts_token_count", None),
        )
        actual_model = getattr(sdk_response, "model_version", None) or requested_model
        request_id = getattr(sdk_response, "response_id", None)

        if finish_reason in (LLMFinishReason.SAFETY, LLMFinishReason.RECITATION):
            raise LLMContentFilteredError(
                f"Gemini response blocked by content filter ({finish_name}).",
                provider=LLMProviderName.GEMINI.value,
            )

        if reject_truncated and finish_reason == LLMFinishReason.MAX_TOKENS:
            raise LLMTruncatedResponseError(
                "Gemini structured output was truncated due to MAX_TOKENS.",
                provider=LLMProviderName.GEMINI.value,
                usage=usage,
                finish_reason=finish_name,
                request_id=request_id,
            )
        if reject_truncated and finish_reason in (
            LLMFinishReason.ERROR,
            LLMFinishReason.UNKNOWN,
        ):
            raise LLMResponseValidationError(
                f"Gemini structured generation ended with incomplete or unknown finish reason ({finish_name}).",
                provider=LLMProviderName.GEMINI.value,
            )

        text_parts: list[str] = []
        content = getattr(primary, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and part_text:
                text_parts.append(part_text)

        combined_text = "".join(text_parts)
        if not combined_text.strip():
            raise LLMEmptyResponseError(
                "Gemini returned an empty candidate response.",
                provider=LLMProviderName.GEMINI.value,
            )

        return combined_text, finish_reason, finish_name, usage, actual_model, request_id

    def _map_response(
        self,
        sdk_response: Any,
        *,
        requested_model: str,
        latency_ms: float,
    ) -> LLMResponse:
        combined_text, finish_reason, finish_name, usage, actual_model, request_id = (
            self._extract_candidate_payload(
                sdk_response,
                requested_model=requested_model,
                reject_truncated=False,
            )
        )
        return LLMResponse(
            content=combined_text,
            provider=LLMProviderName.GEMINI,
            model=actual_model,
            requested_model=requested_model,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
            request_id=request_id,
            raw_metadata={
                "finish_reason_raw": finish_name,
                "truncated": finish_reason == LLMFinishReason.MAX_TOKENS,
                "offline_mock": self._is_offline_mock_execution(),
            },
        )

    @staticmethod
    def _map_finish_reason(finish_name: str) -> LLMFinishReason:
        if finish_name == "STOP":
            return LLMFinishReason.STOP
        if finish_name == "MAX_TOKENS":
            return LLMFinishReason.MAX_TOKENS
        if finish_name in _SAFETY_FINISH_REASONS:
            return LLMFinishReason.SAFETY
        if finish_name in _RECITATION_FINISH_REASONS:
            return LLMFinishReason.RECITATION
        if finish_name in _ERROR_FINISH_REASONS:
            return LLMFinishReason.ERROR
        return LLMFinishReason.UNKNOWN

    @staticmethod
    def _classify_exception(exc: Exception) -> LLMServiceError:
        provider = LLMProviderName.GEMINI.value

        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "") or "")
            msg = str(getattr(exc, "message", "") or str(exc))
            combined = f"{status} {msg}".lower()
            retry_after = GeminiLLMProvider._extract_retry_after(exc)

            if code == 400:
                return LLMConfigurationError(
                    "Gemini rejected the request as invalid (HTTP 400).",
                    provider=provider,
                    status_code=400,
                )
            if code == 401:
                return LLMAuthenticationError(
                    "Gemini authentication failed (HTTP 401).",
                    provider=provider,
                    status_code=401,
                )
            if code == 403:
                return LLMPermissionError(
                    "Gemini permission denied (HTTP 403).",
                    provider=provider,
                    status_code=403,
                )
            if code == 404:
                return LLMModelNotFoundError(
                    "Configured Gemini model or resource was not found (HTTP 404).",
                    provider=provider,
                    status_code=404,
                )
            if code == 429:
                if any(
                    marker in combined
                    for marker in ("per day", "daily", "rpd", "requests_per_day")
                ):
                    return LLMDailyQuotaExhaustedError(
                        "Gemini daily generation quota exhausted (HTTP 429).",
                        provider=provider,
                        status_code=429,
                    )
                err = LLMRateLimitError(
                    f"Gemini rate limit exceeded (HTTP 429){f'; retry_after={retry_after}s' if retry_after else ''}.",
                    provider=provider,
                    status_code=429,
                )
                return err
            if code in (500, 502, 503, 504):
                return LLMTransientError(
                    f"Gemini service temporarily unavailable (HTTP {code}).",
                    provider=provider,
                    status_code=code,
                )
            return LLMServiceError(
                f"Gemini API error (HTTP {code or 'unknown'}).",
                provider=provider,
                status_code=code if isinstance(code, int) else None,
            )

        if isinstance(exc, (socket.gaierror, ConnectionError, OSError)):
            return LLMTransientError(
                f"Network failure while contacting Gemini: {type(exc).__name__}.",
                provider=provider,
            )

        return LLMServiceError(
            f"Unexpected Gemini provider failure: {type(exc).__name__}.",
            provider=provider,
        )

    @staticmethod
    def _extract_retry_after(exc: genai_errors.APIError) -> str | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers and hasattr(headers, "get"):
            val = headers.get("retry-after") or headers.get("Retry-After")
            if val is not None:
                cleaned = str(val).strip()
                if cleaned.isdigit():
                    return cleaned
        return None
