"""Helpers connecting RenderedPrompt, RAG RetrievalContext, and LLMRequest contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.ai.prompts.exceptions import PromptTrustViolationError
from app.schemas.llm import LLMRequest, LLMStructuredRequest
from app.schemas.prompt import RenderedPrompt
from app.schemas.retrieval import RetrievalContext, RetrievalPurpose


def rendered_prompt_to_llm_request(
    rendered: RenderedPrompt,
    *,
    request_id: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
) -> LLMRequest:
    """Convert a RenderedPrompt into a provider-independent LLMRequest."""
    metadata: dict[str, Any] = {
        "prompt_id": rendered.prompt_id,
        "prompt_version": rendered.prompt_version,
        "template_fingerprint": rendered.template_fingerprint,
    }
    if request_id is not None:
        metadata["request_id"] = request_id

    return LLMRequest(
        messages=list(rendered.messages),
        system_instruction=rendered.system_instruction,
        model=model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        purpose=rendered.purpose,
        metadata=metadata,
    )


def rendered_prompt_to_structured_request(
    rendered: RenderedPrompt,
    response_model: type[BaseModel],
    *,
    request_id: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
) -> LLMStructuredRequest:
    """Convert a RenderedPrompt into a structured request using a trusted Pydantic class."""
    if not (isinstance(response_model, type) and issubclass(response_model, BaseModel)):
        raise PromptTrustViolationError(
            "response_model must be a trusted Pydantic BaseModel class.",
            prompt_id=rendered.prompt_id,
        )
    if (
        rendered.response_schema_name is not None
        and response_model.__name__ != rendered.response_schema_name
    ):
        raise PromptTrustViolationError(
            f"Trusted response model '{response_model.__name__}' does not match template schema '{rendered.response_schema_name}'.",
            prompt_id=rendered.prompt_id,
        )

    metadata: dict[str, Any] = {
        "prompt_id": rendered.prompt_id,
        "prompt_version": rendered.prompt_version,
        "template_fingerprint": rendered.template_fingerprint,
    }
    if request_id is not None:
        metadata["request_id"] = request_id

    return LLMStructuredRequest(
        messages=list(rendered.messages),
        system_instruction=rendered.system_instruction,
        model=model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        purpose=rendered.purpose,
        metadata=metadata,
        response_schema=response_model,
        schema_name=response_model.__name__,
    )


def extract_context_for_prompt(
    retrieval_context: RetrievalContext,
    *,
    expected_purpose: RetrievalPurpose,
) -> str:
    """Validate RAG visibility boundaries before passing retrieved text as untrusted data."""
    if retrieval_context.retrieval_purpose != expected_purpose:
        raise PromptTrustViolationError(
            f"RetrievalContext purpose '{retrieval_context.retrieval_purpose}' violates expected prompt boundary '{expected_purpose}'."
        )
    return retrieval_context.context_text
