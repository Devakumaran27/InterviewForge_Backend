"""Asynchronous NVIDIA NIM LLM provider adapter over the OpenAI-compatible HTTP endpoint."""

from __future__ import annotations

import httpx

from app.ai.llm.capabilities import ProviderCapabilityRegistry
from app.ai.llm.exceptions import LLMConfigurationError
from app.ai.llm.providers.openai_compat import OpenAICompatibleHTTPProvider
from app.config import Settings, get_settings
from app.schemas.llm import LLMProviderName

NVIDIA_CHAT_COMPLETIONS_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


class NvidiaLLMProvider(OpenAICompatibleHTTPProvider):
    """NVIDIA NIM hosted inference adapter (disabled for live execution by default)."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        model: str | None = None,
        api_key: str | None = None,
        live_enabled: bool | None = None,
        capability_registry: ProviderCapabilityRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        cfg = settings or get_settings()
        resolved_model = (model or cfg.nvidia_llm_model or "").strip()
        if not resolved_model:
            raise LLMConfigurationError("NVIDIA_LLM_MODEL must be configured.", provider=LLMProviderName.NVIDIA.value)
        resolved_key = api_key if api_key is not None else (
            cfg.nvidia_api_key.get_secret_value() if cfg.nvidia_api_key is not None else None
        )
        super().__init__(
            provider=LLMProviderName.NVIDIA,
            endpoint_url=NVIDIA_CHAT_COMPLETIONS_URL,
            api_key=resolved_key,
            model=resolved_model,
            live_enabled=bool(cfg.nvidia_enabled if live_enabled is None else live_enabled),
            timeout_seconds=cfg.llm_timeout_seconds,
            default_temperature=cfg.llm_temperature,
            default_max_output_tokens=cfg.llm_max_output_tokens,
            capability_registry=capability_registry,
            http_client=http_client,
        )
