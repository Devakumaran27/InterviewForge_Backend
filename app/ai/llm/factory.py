"""Explicit, lazy LLM provider factory and offline mock provider."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.capabilities import ProviderCapabilityRegistry
from app.ai.llm.providers.gemini import GeminiLLMProvider
from app.ai.llm.providers.groq import GroqLLMProvider
from app.ai.llm.providers.nvidia import NvidiaLLMProvider
from app.ai.llm.exceptions import (
    LLMConfigurationError,
    LLMLiveDisabledError,
    LLMProviderNotImplementedError,
    LLMResponseValidationError,
    LLMUnsupportedProviderError,
)
from app.config import Settings
from app.schemas.llm import (
    LLMFinishReason,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMUsage,
)

ProviderBuilder = Callable[[Settings], BaseLLMProvider]


class OfflineMockLLMProvider(BaseLLMProvider):
    """Deterministic, zero-network mock LLM provider for offline testing."""

    def __init__(
        self,
        model: str = "mock-offline-v1",
        *,
        canned_text: str | None = None,
        canned_structured: dict[str, Any] | list[Any] | None = None,
        usage: LLMUsage | None = None,
    ) -> None:
        self._model = model
        self._canned_text = canned_text
        self._canned_structured = canned_structured
        self._usage = usage or LLMUsage()
        self._closed = False
        self.call_history: list[LLMRequest | LLMStructuredRequest] = []

    @property
    def provider_name(self) -> LLMProviderName:
        return LLMProviderName.MOCK

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_closed(self) -> bool:
        return self._closed

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        self.call_history.append(request)
        last_message = request.messages[-1].content
        content = (
            self._canned_text
            if self._canned_text is not None
            else f"[mock:{request.purpose.value}] {last_message}"
        )
        return LLMResponse(
            content=content,
            provider=LLMProviderName.MOCK,
            model=request.model or self._model,
            finish_reason=LLMFinishReason.STOP,
            usage=self._usage.model_copy(),
            latency_ms=0.1,
            request_id="mock-req-text",
            raw_metadata={"offline": True, "purpose": request.purpose.value},
        )

    async def generate_structured(
        self, request: LLMStructuredRequest
    ) -> LLMStructuredResponse:
        self.call_history.append(request)
        payload: dict[str, Any] | list[Any]
        if self._canned_structured is not None:
            payload = self._canned_structured
        else:
            payload = self._synthesize_payload(request.response_schema)

        parsed: dict[str, Any] | list[Any] | BaseModel = payload
        if isinstance(request.response_schema, type) and issubclass(
            request.response_schema, BaseModel
        ):
            try:
                parsed = request.response_schema.model_validate(payload)
            except ValidationError as exc:
                raise LLMResponseValidationError(
                    f"Mock structured output failed schema validation: {exc}",
                    provider=LLMProviderName.MOCK.value,
                ) from exc

        raw_text = (
            parsed.model_dump_json()
            if isinstance(parsed, BaseModel)
            else json.dumps(parsed)
        )
        return LLMStructuredResponse(
            parsed=parsed,
            raw_text=raw_text,
            provider=LLMProviderName.MOCK,
            model=request.model or self._model,
            finish_reason=LLMFinishReason.STOP,
            usage=self._usage.model_copy(),
            latency_ms=0.1,
            request_id="mock-req-structured",
            raw_metadata={"offline": True, "purpose": request.purpose.value},
        )

    @staticmethod
    def _synthesize_payload(
        schema: dict[str, Any] | type[BaseModel],
    ) -> dict[str, Any]:
        if isinstance(schema, dict):
            properties = schema.get("properties", {})
            if isinstance(properties, dict) and properties:
                return {key: f"mock_{key}" for key in properties}
            return {"status": "ok", "mock": True}

        # Build a minimal deterministic dict for Pydantic model schemas.
        fields: dict[str, Any] = {}
        for name, field_info in schema.model_fields.items():
            if not field_info.is_required():
                continue
            annotation = field_info.annotation
            if annotation is int:
                fields[name] = 1
            elif annotation is float:
                fields[name] = 1.0
            elif annotation is bool:
                fields[name] = True
            elif annotation is list:
                fields[name] = []
            elif annotation is dict:
                fields[name] = {}
            else:
                fields[name] = f"mock_{name}"
        return fields

    def get_model_info(self) -> LLMModelInfo:
        return LLMModelInfo(
            provider=LLMProviderName.MOCK,
            model=self._model,
            supports_structured_output=True,
            supports_system_instruction=True,
            is_live_capable=False,
            max_output_tokens=2048,
        )

    async def close(self) -> None:
        self._closed = True


def _unimplemented_provider_builder(
    provider: LLMProviderName,
) -> ProviderBuilder:
    def _builder(settings: Settings) -> BaseLLMProvider:
        raise LLMProviderNotImplementedError(
            f"LLM provider '{provider.value}' is recognized but not yet implemented in Phase 5.2.",
            provider=provider.value,
        )

    return _builder


class LLMProviderFactory:
    """Explicit registry and lazy factory for provider-independent LLM instances."""

    def __init__(
        self,
        *,
        register_defaults: bool = True,
        capability_registry: ProviderCapabilityRegistry | None = None,
    ) -> None:
        self._registry: dict[LLMProviderName, ProviderBuilder] = {}
        self._capabilities = capability_registry or ProviderCapabilityRegistry()
        self._default_gemini_builder: ProviderBuilder = (
            lambda settings: GeminiLLMProvider(settings=settings)
        )
        self._default_groq_builder: ProviderBuilder = (
            lambda settings: GroqLLMProvider(settings=settings, capability_registry=self._capabilities)
        )
        self._default_nvidia_builder: ProviderBuilder = (
            lambda settings: NvidiaLLMProvider(settings=settings, capability_registry=self._capabilities)
        )
        if register_defaults:
            self.register_provider(
                LLMProviderName.MOCK,
                lambda settings: OfflineMockLLMProvider(model=settings.llm_model),
            )
            self.register_provider(
                LLMProviderName.GEMINI,
                self._default_gemini_builder,
            )
            self.register_provider(
                LLMProviderName.GROQ,
                self._default_groq_builder,
            )
            self.register_provider(
                LLMProviderName.NVIDIA,
                self._default_nvidia_builder,
            )
            self.register_provider(
                LLMProviderName.OPENAI,
                _unimplemented_provider_builder(LLMProviderName.OPENAI),
            )
            self.register_provider(
                LLMProviderName.ANTHROPIC,
                _unimplemented_provider_builder(LLMProviderName.ANTHROPIC),
            )

    def register_provider(
        self,
        provider: LLMProviderName | str,
        builder: ProviderBuilder,
    ) -> None:
        """Register or override a lazy provider builder."""
        normalized = self._parse_provider(provider)
        self._registry[normalized] = builder

    def get_registered_providers(self) -> tuple[LLMProviderName, ...]:
        """Return currently registered provider identifiers."""
        return tuple(self._registry.keys())

    def create_provider(
        self,
        settings: Settings,
        *,
        provider_override: LLMProviderName | str | None = None,
        live_quota_authorized: bool = False,
        http_client: httpx.AsyncClient | None = None,
    ) -> BaseLLMProvider:
        """Instantiate the configured LLM provider lazily without silent fallback."""
        raw_provider = (
            provider_override
            if provider_override is not None
            else settings.llm_provider
        )
        normalized = self._parse_provider(raw_provider)

        builder = self._registry.get(normalized)
        if builder is None:
            raise LLMConfigurationError(
                f"No builder registered for LLM provider '{normalized.value}'.",
                provider=normalized.value,
            )
        if normalized == LLMProviderName.GEMINI and live_quota_authorized and builder is self._default_gemini_builder:
            return GeminiLLMProvider(settings=settings, live_quota_authorized=True)
        if normalized == LLMProviderName.GROQ and builder is self._default_groq_builder:
            if live_quota_authorized and not settings.groq_enabled:
                raise LLMLiveDisabledError("Groq live execution is disabled (GROQ_ENABLED=false).", provider="groq")
            return GroqLLMProvider(settings=settings, capability_registry=self._capabilities, http_client=http_client)
        if normalized == LLMProviderName.NVIDIA and builder is self._default_nvidia_builder:
            if live_quota_authorized and not settings.nvidia_enabled:
                raise LLMLiveDisabledError("NVIDIA live execution is disabled (NVIDIA_ENABLED=false).", provider="nvidia")
            return NvidiaLLMProvider(settings=settings, capability_registry=self._capabilities, http_client=http_client)
        return builder(settings)

    @staticmethod
    def _parse_provider(provider: LLMProviderName | str) -> LLMProviderName:
        if isinstance(provider, LLMProviderName):
            return provider
        cleaned = provider.strip().lower()
        try:
            return LLMProviderName(cleaned)
        except ValueError as exc:
            raise LLMUnsupportedProviderError(
                f"Unsupported LLM provider '{provider}'.",
                provider=cleaned or None,
            ) from exc
