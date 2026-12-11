"""Unit tests for prompt variable validation, trust boundaries, and safe logging (Task 21)."""

from __future__ import annotations

import logging
import math

import pytest
from pydantic import BaseModel, ConfigDict

from app.ai.prompts import (
    InvalidPromptTemplateError,
    InvalidPromptVariableError,
    MissingPromptVariableError,
    PromptRegistry,
    PromptRenderer,
    PromptSizeExceededError,
    PromptTrustViolationError,
    UnexpectedPromptVariableError,
    extract_context_for_prompt,
    rendered_prompt_to_structured_request,
)
from app.ai.prompts.templates import (
    SyntheticClassificationOutput,
    register_synthetic_templates,
)
from app.schemas.prompt import (
    PromptRenderRequest,
    PromptTemplate,
    PromptVariableDefinition,
    PromptVariableTrustLevel,
    PromptVariableType,
)
from app.schemas.retrieval import RetrievalContext


class _WrongModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    other: str


def test_variable_validation_errors_and_sanitization() -> None:
    registry = register_synthetic_templates()

    with pytest.raises(MissingPromptVariableError):
        registry.render(
            PromptRenderRequest(prompt_id="synthetic.summarization", variables={})
        )

    with pytest.raises(UnexpectedPromptVariableError):
        registry.render(
            PromptRenderRequest(
                prompt_id="synthetic.summarization",
                variables={"text": "ok", "unexpected": "bad"},
            )
        )

    with pytest.raises(InvalidPromptVariableError) as exc_info:
        registry.render(
            PromptRenderRequest(
                prompt_id="synthetic.summarization",
                variables={"text": "   "},
            )
        )
    assert "AIza" not in str(exc_info.value)

    # Incorrect types (no silent coercion: "3" != int, True != int)
    for bad_max in ("3", True, 3.5):
        with pytest.raises(InvalidPromptVariableError):
            registry.render(
                PromptRenderRequest(
                    prompt_id="synthetic.summarization",
                    variables={"text": "Valid text", "max_sentences": bad_max},
                )
            )


def test_collection_bounds_depth_and_non_finite_rejection() -> None:
    tmpl = PromptTemplate(
        prompt_id="synthetic.container_validation",
        version="1.0.0",
        name="Container Validation",
        description="Tests list/object bounds, depth, and non-finite numbers.",
        system_instruction_template="System instruction.",
        user_message_template="{items}\n{meta}",
        required_variables=(
            PromptVariableDefinition(
                name="items",
                var_type=PromptVariableType.LIST,
                trust_level=PromptVariableTrustLevel.UNTRUSTED,
                required=True,
                max_items=3,
                max_depth=2,
            ),
            PromptVariableDefinition(
                name="meta",
                var_type=PromptVariableType.OBJECT,
                trust_level=PromptVariableTrustLevel.UNTRUSTED,
                required=True,
                max_items=3,
                max_depth=2,
            ),
        ),
    )
    renderer = PromptRenderer()

    with pytest.raises(PromptSizeExceededError):
        renderer.render(tmpl, {"items": ["a", "b", "c", "d"], "meta": {"k": "v"}})

    with pytest.raises(InvalidPromptVariableError):
        renderer.render(tmpl, {"items": [[[1]]], "meta": {"k": "v"}})

    with pytest.raises(InvalidPromptVariableError):
        renderer.render(tmpl, {"items": [math.nan], "meta": {"k": "v"}})

    with pytest.raises(InvalidPromptVariableError):
        renderer.render(tmpl, {"items": ["ok"], "meta": {"k": math.inf}})


def test_trust_violations_schema_mismatch_and_candidate_context_boundaries() -> None:
    registry = PromptRegistry()

    # Untrusted variable cannot be placed in system_instruction_template
    bad_trust = PromptTemplate(
        prompt_id="synthetic.bad_trust",
        version="1.0.0",
        name="Bad Trust",
        description="Untrusted variable in system instruction.",
        system_instruction_template="System: {candidate_text}",
        user_message_template="User: {candidate_text}",
        required_variables=(
            PromptVariableDefinition(
                name="candidate_text",
                var_type=PromptVariableType.STRING,
                trust_level=PromptVariableTrustLevel.UNTRUSTED,
                required=True,
            ),
        ),
    )
    with pytest.raises(PromptTrustViolationError):
        registry.register(bad_trust)

    # Overlapping required & optional variable definitions rejected
    overlap = PromptTemplate(
        prompt_id="synthetic.overlap",
        version="1.0.0",
        name="Overlap",
        description="Duplicate var definition.",
        system_instruction_template="System.",
        user_message_template="{dup}",
        required_variables=(
            PromptVariableDefinition(
                name="dup",
                var_type=PromptVariableType.STRING,
                required=True,
            ),
        ),
        optional_variables=(
            PromptVariableDefinition(
                name="dup",
                var_type=PromptVariableType.STRING,
                required=False,
            ),
        ),
    )
    with pytest.raises(InvalidPromptTemplateError):
        registry.register(overlap)

    # Response schema mismatch rejected
    reg2 = register_synthetic_templates()
    rendered = reg2.render(
        PromptRenderRequest(
            prompt_id="synthetic.classification",
            variables={"input_text": "Valid query."},
        )
    )
    with pytest.raises(PromptTrustViolationError):
        rendered_prompt_to_structured_request(rendered, _WrongModel)

    # Candidate-safe RAG visibility boundary
    internal_ctx = RetrievalContext(
        retrieval_purpose="internal_assessment",
        context_text="Reference Answer: B-Tree maintains sorted keys.",
        included_record_ids=["q_001"],
        dropped_record_ids=[],
        estimated_tokens=12,
        token_budget=512,
    )
    with pytest.raises(PromptTrustViolationError):
        extract_context_for_prompt(internal_ctx, expected_purpose="candidate_question")

    safe_ctx = RetrievalContext(
        retrieval_purpose="candidate_question",
        context_text="Prompt: Explain B-Tree indexes.",
        included_record_ids=["q_001"],
        dropped_record_ids=[],
        estimated_tokens=8,
        token_budget=512,
    )
    assert extract_context_for_prompt(safe_ctx, expected_purpose="candidate_question") == safe_ctx.context_text


def test_renderer_logging_never_exposes_prompts_secrets_or_candidate_answers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.ai.prompts.renderer")
    registry = register_synthetic_templates()
    secret_input = "Candidate secret answer " + "AIza" + "SySecretKey123456789012345678 postgresql://user:pass@host/db"

    rendered = registry.render(
        PromptRenderRequest(
            prompt_id="synthetic.classification",
            variables={"input_text": secret_input},
        )
    )
    assert "synthetic.classification" in repr(rendered)
    assert "AIzaSySecretKey" not in repr(rendered)
    assert "AIzaSySecretKey" not in caplog.text
    assert "Candidate secret answer" not in caplog.text
    assert "postgresql://user:pass" not in caplog.text
    assert "synthetic.classification" in caplog.text
    assert SyntheticClassificationOutput.__name__ == rendered.response_schema_name
