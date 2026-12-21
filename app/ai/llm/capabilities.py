"""Typed model capability registry distinguishing documented, configured, and verified eligibility."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from app.ai.llm.exceptions import LLMConfigurationError, LLMSchemaUnsupportedError
from app.schemas.llm import (
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMStructuredRequest,
    LLMToolRequest,
)


class CapabilitySource(StrEnum):
    """Origin of a model capability declaration."""

    DOCUMENTED_PROVIDER = "documented_provider"
    CONFIGURED_MODEL = "configured_model"
    ACCOUNT_VERIFIED = "account_verified"


class ModelCapabilityDeclaration(BaseModel):
    """Explicit provider/model capability contract."""

    model_config = ConfigDict(extra="forbid")

    provider: LLMProviderName
    model: str = Field(..., min_length=1)
    supports_text: bool = True
    supports_json_object: bool = False
    supports_strict_json_schema: bool = False
    supports_function_calling: bool = False
    supports_tool_calling: bool = False
    supports_system_instruction: bool = True
    supports_async: bool = True
    context_window: int | None = Field(default=None, ge=1)
    max_output_tokens: int | None = Field(default=None, ge=1)
    source: CapabilitySource = CapabilitySource.CONFIGURED_MODEL
    account_verified: bool = False

    def to_model_info(self, *, is_live_capable: bool) -> LLMModelInfo:
        """Project capability declaration into public LLMModelInfo."""
        return LLMModelInfo(
            provider=self.provider,
            model=self.model,
            supports_structured_output=self.supports_strict_json_schema or self.supports_json_object,
            supports_json_object=self.supports_json_object,
            supports_strict_json_schema=self.supports_strict_json_schema,
            supports_function_calling=self.supports_function_calling,
            supports_tool_calling=self.supports_tool_calling,
            supports_system_instruction=self.supports_system_instruction,
            supports_async=self.supports_async,
            is_live_capable=is_live_capable,
            context_window=self.context_window,
            max_output_tokens=self.max_output_tokens,
        )


def _default_documented_declarations() -> list[ModelCapabilityDeclaration]:
    src = CapabilitySource.DOCUMENTED_PROVIDER
    return [
        ModelCapabilityDeclaration(
            provider=LLMProviderName.GEMINI, model="gemini-3.5-flash-lite",
            supports_json_object=True, supports_strict_json_schema=True,
            supports_function_calling=True, supports_tool_calling=True,
            context_window=1048576, max_output_tokens=65536, source=src,
        ),
        ModelCapabilityDeclaration(
            provider=LLMProviderName.GEMINI, model="gemini-2.5-flash-lite",
            supports_json_object=True, supports_strict_json_schema=True,
            supports_function_calling=True, supports_tool_calling=True,
            context_window=1048576, max_output_tokens=65536, source=src,
        ),
        ModelCapabilityDeclaration(
            provider=LLMProviderName.GROQ, model="openai/gpt-oss-20b",
            supports_json_object=True, supports_strict_json_schema=True,
            supports_function_calling=True, supports_tool_calling=True,
            context_window=131072, max_output_tokens=8192, source=src,
        ),
        ModelCapabilityDeclaration(
            provider=LLMProviderName.GROQ, model="llama-3.3-70b-versatile",
            supports_json_object=True, supports_strict_json_schema=False,
            supports_function_calling=True, supports_tool_calling=True,
            context_window=131072, max_output_tokens=32768, source=src,
        ),
        ModelCapabilityDeclaration(
            provider=LLMProviderName.NVIDIA, model="meta/llama-3.3-70b-instruct",
            supports_json_object=True, supports_strict_json_schema=False,
            supports_function_calling=True, supports_tool_calling=True,
            context_window=131072, max_output_tokens=4096, source=src,
        ),
    ]


class ProviderCapabilityRegistry:
    """Registry of model capabilities that fails closed on unknown or unsupported requests."""

    def __init__(self, *, register_defaults: bool = True) -> None:
        self._entries: dict[tuple[LLMProviderName, str], ModelCapabilityDeclaration] = {}
        if register_defaults:
            for item in _default_documented_declarations():
                self.register(item)

    def register(self, declaration: ModelCapabilityDeclaration) -> None:
        """Register or override a capability declaration for a (provider, model) pair."""
        self._entries[(declaration.provider, declaration.model.strip())] = declaration

    def resolve(self, provider: LLMProviderName, model: str) -> ModelCapabilityDeclaration:
        """Resolve capability declaration or return conservative fail-closed defaults."""
        cleaned = model.strip()
        found = self._entries.get((provider, cleaned))
        if found is not None:
            return found
        return ModelCapabilityDeclaration(
            provider=provider,
            model=cleaned or "unknown",
            supports_text=True,
            supports_json_object=False,
            supports_strict_json_schema=False,
            supports_function_calling=False,
            supports_tool_calling=False,
            supports_system_instruction=True,
            supports_async=True,
            source=CapabilitySource.CONFIGURED_MODEL,
            account_verified=False,
        )

    def validate_request(
        self, provider: LLMProviderName, model: str, request: LLMRequest
    ) -> ModelCapabilityDeclaration:
        """Validate request requirements against declared model capabilities."""
        cap = self.resolve(provider, model)
        if request.system_instruction and not cap.supports_system_instruction:
            raise LLMConfigurationError(
                f"Model '{cap.model}' does not support system instructions.",
                provider=provider.value,
            )
        if isinstance(request, LLMStructuredRequest):
            self._validate_structured_capability(provider, cap, request)
        if isinstance(request, LLMToolRequest) and not cap.supports_tool_calling:
            raise LLMSchemaUnsupportedError(
                f"Model '{cap.model}' does not support native tool calling.",
                provider=provider.value,
            )
        self._validate_token_limits(provider, cap, request)
        return cap

    @staticmethod
    def _validate_structured_capability(
        provider: LLMProviderName, cap: ModelCapabilityDeclaration, request: LLMStructuredRequest
    ) -> None:
        if request.require_strict_schema and not cap.supports_strict_json_schema:
            raise LLMSchemaUnsupportedError(
                f"Model '{cap.model}' does not support strict JSON schema output.",
                provider=provider.value,
            )
        if not request.require_strict_schema and not (cap.supports_strict_json_schema or cap.supports_json_object):
            raise LLMSchemaUnsupportedError(
                f"Model '{cap.model}' does not support structured JSON output.",
                provider=provider.value,
            )

    @staticmethod
    def _validate_token_limits(
        provider: LLMProviderName, cap: ModelCapabilityDeclaration, request: LLMRequest
    ) -> None:
        if cap.max_output_tokens is not None and request.max_output_tokens is not None:
            if request.max_output_tokens > cap.max_output_tokens:
                raise LLMConfigurationError(
                    f"Requested max_output_tokens ({request.max_output_tokens}) exceeds model limit ({cap.max_output_tokens}).",
                    provider=provider.value,
                )
        if cap.context_window is not None:
            est_chars = sum(len(m.content) for m in request.messages) + len(request.system_instruction or "")
            est_tokens = max(1, est_chars // 4)
            if est_tokens > cap.context_window:
                raise LLMConfigurationError(
                    f"Estimated input tokens ({est_tokens}) exceed model context window ({cap.context_window}).",
                    provider=provider.value,
                )
