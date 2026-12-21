"""Asynchronous langchain-core RunnableLambda adapters over InterviewForge LLMService."""

from __future__ import annotations

from typing import Any, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableSequence
from pydantic import BaseModel

from app.ai.prompts.registry import PromptRegistry
from app.schemas.llm import LLMStructuredResponse
from app.schemas.prompt import PromptRenderRequest, RenderedPrompt
from app.services.llm_service import LLMService

ParsedModelT = TypeVar("ParsedModelT", bound=BaseModel)


def create_prompt_render_runnable(
    registry: PromptRegistry,
    *,
    prompt_id: str,
    version: str | None = None,
    name: str | None = None,
) -> RunnableLambda[dict[str, Any], RenderedPrompt]:
    """Wrap PromptRegistry.render as a langchain-core RunnableLambda."""

    def _render(variables: dict[str, Any]) -> RenderedPrompt:
        return registry.render(
            PromptRenderRequest(
                prompt_id=prompt_id,
                version=version,
                variables=variables,
            )
        )

    return RunnableLambda(_render, name=name or f"render:{prompt_id}")


def create_structured_llm_runnable(
    llm_service: LLMService,
    response_model: type[ParsedModelT],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
    name: str | None = None,
) -> RunnableLambda[RenderedPrompt, LLMStructuredResponse[ParsedModelT]]:
    """Wrap LLMService.generate_structured_from_rendered_prompt as an async RunnableLambda.

    Preserves all LLMService quota, token budget, retry, execution guard, and
    structured output controls without introducing a second LLM client.
    """

    async def _invoke(rendered: RenderedPrompt) -> LLMStructuredResponse[ParsedModelT]:
        return await llm_service.generate_structured_from_rendered_prompt(
            rendered,
            response_model,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )

    return RunnableLambda(_invoke, name=name or f"llm_structured:{response_model.__name__}")


def create_structured_prompt_chain(
    registry: PromptRegistry,
    llm_service: LLMService,
    *,
    prompt_id: str,
    response_model: type[ParsedModelT],
    version: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
) -> RunnableSequence[dict[str, Any], LLMStructuredResponse[ParsedModelT]]:
    """Compose PromptRegistry, ChatPromptTemplate, and LLMService via LCEL pipe."""
    chat_prompt = ChatPromptTemplate.from_messages(
        [("system", "{system_prompt}"), ("human", "{user_prompt}")]
    )

    def _render_and_format(variables: dict[str, Any]) -> dict[str, Any]:
        rendered = registry.render(
            PromptRenderRequest(prompt_id=prompt_id, version=version, variables=variables)
        )
        user_text = rendered.messages[-1].content if rendered.messages else ""
        chat_value = chat_prompt.invoke(
            {"system_prompt": rendered.system_instruction or "", "user_prompt": user_text}
        )
        return {"rendered": rendered, "chat_value": chat_value}

    async def _invoke_structured(payload: dict[str, Any]) -> LLMStructuredResponse[ParsedModelT]:
        rendered: RenderedPrompt = payload["rendered"]
        return await llm_service.generate_structured_from_rendered_prompt(
            rendered,
            response_model,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )

    return RunnableLambda(_render_and_format, name=f"render_chat:{prompt_id}") | RunnableLambda(
        _invoke_structured, name=f"llm_structured:{response_model.__name__}"
    )
