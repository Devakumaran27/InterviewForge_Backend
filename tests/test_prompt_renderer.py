"""Unit tests for safe PromptRenderer and LLMService integration (Task 20)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.ai.llm import GeminiLLMProvider, LLMProviderFactory
from app.ai.prompts import (
    PromptRegistry,
    PromptRenderer,
    PromptSizeExceededError,
    rendered_prompt_to_llm_request,
)
from app.ai.prompts.templates import (
    SyntheticClassificationOutput,
    register_synthetic_templates,
)
from app.config import Settings
from app.schemas.llm import LLMGenerationPurpose, LLMProviderName
from app.schemas.prompt import (
    PromptRenderRequest,
    PromptTemplate,
    PromptVariableDefinition,
    PromptVariableTrustLevel,
    PromptVariableType,
)
from app.services.llm_service import LLMService

TEST_DB_URL = "postgresql://user:pass@localhost:5432/interviewforge_test"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=TEST_DB_URL, **kwargs)


def test_renderer_substitutes_placeholders_optional_defaults_and_literal_braces() -> None:
    registry = PromptRegistry()
    tmpl = PromptTemplate(
        prompt_id="synthetic.braces_test",
        version="1.0.0",
        name="Braces",
        description="Literal braces and multiple placeholders.",
        purpose=LLMGenerationPurpose.GENERAL,
        system_instruction_template="Role: {role}. Literal JSON example: {{key: value}}.",
        user_message_template="Count={count}\nInput:\n{user_text}",
        required_variables=(
            PromptVariableDefinition(
                name="role",
                var_type=PromptVariableType.STRING,
                trust_level=PromptVariableTrustLevel.TRUSTED,
                required=True,
            ),
            PromptVariableDefinition(
                name="user_text",
                var_type=PromptVariableType.STRING,
                trust_level=PromptVariableTrustLevel.UNTRUSTED,
                required=True,
                untrusted_tag="untrusted_payload",
            ),
        ),
        optional_variables=(
            PromptVariableDefinition(
                name="count",
                var_type=PromptVariableType.INTEGER,
                trust_level=PromptVariableTrustLevel.TRUSTED,
                required=False,
                default_value=2,
            ),
        ),
    )
    registry.register(tmpl)

    rendered = registry.render(
        PromptRenderRequest(
            prompt_id="synthetic.braces_test",
            variables={
                "role": "reviewer",
                "user_text": "Line 1 🚀\nLine 2 with </untrusted_payload> and {role} and {0.__class__} and {{x}}",
            },
        )
    )
    assert "{key: value}" in rendered.system_instruction
    assert "Role: reviewer." in rendered.system_instruction
    assert "Count=2" in rendered.messages[0].content
    assert "<untrusted_payload>" in rendered.messages[0].content
    # Closing delimiter tag must be escaped
    assert "&lt;/untrusted_payload&gt;" in rendered.messages[0].content
    # User-provided template expressions remain literal, not recursively substituted
    assert "{role}" in rendered.messages[0].content
    assert "{0.__class__}" in rendered.messages[0].content
    assert "{{x}}" in rendered.messages[0].content
    assert rendered.is_exact_api_token_count is False
    assert rendered.estimated_input_tokens > 0

    # Deterministic rendering
    rendered_2 = registry.render(
        PromptRenderRequest(
            prompt_id="synthetic.braces_test",
            variables={
                "role": "reviewer",
                "user_text": "Line 1 🚀\nLine 2 with </untrusted_payload> and {role} and {0.__class__} and {{x}}",
            },
        )
    )
    assert rendered.system_instruction == rendered_2.system_instruction
    assert rendered.messages[0].content == rendered_2.messages[0].content


def test_renderer_rejects_oversized_prompt_and_converts_to_llm_request() -> None:
    registry = register_synthetic_templates()
    rendered = registry.render(
        PromptRenderRequest(
            prompt_id="synthetic.summarization",
            variables={"text": "Short synthetic input."},
        )
    )
    llm_req = rendered_prompt_to_llm_request(rendered, request_id="req-prompt-1")
    assert llm_req.system_instruction == rendered.system_instruction
    assert llm_req.metadata["prompt_id"] == "synthetic.summarization"
    assert llm_req.metadata["prompt_version"] == "1.0.0"

    tight = PromptTemplate(
        prompt_id="synthetic.tight_limit",
        version="1.0.0",
        name="Tight",
        description="Tight limit.",
        system_instruction_template="System instruction.",
        user_message_template="{text}",
        required_variables=(
            PromptVariableDefinition(
                name="text",
                var_type=PromptVariableType.STRING,
                trust_level=PromptVariableTrustLevel.UNTRUSTED,
                required=True,
            ),
        ),
        max_rendered_bytes=128,
    )
    renderer = PromptRenderer()
    with pytest.raises(PromptSizeExceededError):
        renderer.render(tight, {"text": "A" * 200})


def test_rendered_prompt_structured_generation_via_llm_service() -> None:
    registry = register_synthetic_templates()
    rendered = registry.render(
        PromptRenderRequest(
            prompt_id="synthetic.classification",
            variables={"input_text": "Explain B-Tree indexes in PostgreSQL."},
        )
    )

    async def _generate_content(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                text='{"category": "technical", "confidence": 0.95, "explanation": "Database indexing question."}'
                            )
                        ]
                    ),
                    finish_reason=SimpleNamespace(name="STOP"),
                )
            ],
            usage_metadata=None,
            model_version="gemini-3.5-flash-lite",
            response_id="resp-prompt-struct",
            prompt_feedback=None,
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))
    )
    factory = LLMProviderFactory()
    factory.register_provider(
        LLMProviderName.GEMINI,
        lambda s: GeminiLLMProvider(
            s, mock_sdk_client=fake_client, is_test_mock_client=True
        ),
    )

    async def _run() -> None:
        async with LLMService(_make_settings(llm_provider="gemini"), factory=factory) as svc:
            resp = await svc.generate_structured_from_rendered_prompt(
                rendered, SyntheticClassificationOutput
            )
            assert isinstance(resp.parsed, SyntheticClassificationOutput)
            assert resp.parsed.category == "technical"
            assert resp.usage.prompt_tokens is None

    asyncio.run(_run())
