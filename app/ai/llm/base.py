"""Abstract base interface for provider-independent async LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

from app.ai.llm.exceptions import LLMSchemaUnsupportedError
from app.schemas.llm import (
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMToolRequest,
    LLMToolResponse,
)


class BaseLLMProvider(ABC):
    """Abstract async contract that all LLM provider adapters must implement."""

    @property
    @abstractmethod
    def provider_name(self) -> LLMProviderName:
        """Return the normalized provider identifier."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the default model identifier for this provider instance."""

    @abstractmethod
    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        """Generate an unstructured text response for the given request."""

    @abstractmethod
    async def generate_structured(
        self, request: LLMStructuredRequest
    ) -> LLMStructuredResponse:
        """Generate and validate a structured JSON response against request.response_schema."""

    async def generate_with_tools(self, request: LLMToolRequest) -> LLMToolResponse:
        """Generate a native tool-calling response when supported by the provider."""
        raise LLMSchemaUnsupportedError(
            f"Provider '{self.provider_name.value}' does not support native tool calling.",
            provider=self.provider_name.value,
        )

    @abstractmethod
    def get_model_info(self) -> LLMModelInfo:
        """Return static capability metadata for the configured provider/model."""

    async def close(self) -> None:
        """Release any underlying resources. Must be safe to call multiple times."""
        return None

    async def __aenter__(self) -> BaseLLMProvider:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()
