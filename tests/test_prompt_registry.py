"""Unit tests for PromptRegistry and semantic version management (Task 19)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.ai.prompts import (
    DuplicatePromptVersionError,
    InvalidPromptTemplateError,
    PromptNotFoundError,
    PromptRegistry,
    PromptVersionNotFoundError,
)
from app.ai.prompts.templates import register_synthetic_templates
from app.schemas.llm import LLMGenerationPurpose
from app.schemas.prompt import (
    PromptTemplate,
    PromptVariableDefinition,
    PromptVariableTrustLevel,
    PromptVariableType,
    PromptVersion,
)


def _sample_template(version: str = "1.0.0") -> PromptTemplate:
    return PromptTemplate(
        prompt_id="synthetic.registry_test",
        version=version,
        name="Registry Test",
        description="Template for registry unit tests.",
        purpose=LLMGenerationPurpose.GENERAL,
        system_instruction_template="Follow instructions carefully.",
        user_message_template="Analyze:\n{payload}",
        required_variables=(
            PromptVariableDefinition(
                name="payload",
                var_type=PromptVariableType.STRING,
                trust_level=PromptVariableTrustLevel.UNTRUSTED,
                required=True,
            ),
        ),
    )


def test_registry_registration_explicit_version_and_latest_semver_ordering() -> None:
    registry = register_synthetic_templates()

    assert registry.exists("synthetic.summarization") is True
    assert registry.exists("synthetic.summarization", "1.0.0") is True
    assert registry.exists("synthetic.summarization", "9.9.9") is False
    assert registry.exists("synthetic.nonexistent") is False

    # Semantic version ordering: 1.10.0 > 1.9.0 > 1.0.0
    versions = registry.list_versions("synthetic.version_demo")
    assert versions == ["1.0.0", "1.9.0", "1.10.0"]
    assert registry.get_latest_version("synthetic.version_demo") == "1.10.0"

    latest = registry.get("synthetic.version_demo")
    assert latest.version == "1.10.0"

    explicit = registry.get("synthetic.version_demo", version="1.9.0")
    assert explicit.version == "1.9.0"

    metadata_list = registry.list_prompts()
    assert len(metadata_list) == 4


def test_registry_duplicate_and_unknown_errors() -> None:
    registry = PromptRegistry()
    tmpl = _sample_template("1.0.0")
    registry.register(tmpl)

    with pytest.raises(DuplicatePromptVersionError):
        registry.register(_sample_template("1.0.0"))

    with pytest.raises(PromptNotFoundError):
        registry.get("synthetic.unknown")

    with pytest.raises(PromptVersionNotFoundError):
        registry.get("synthetic.registry_test", version="2.0.0")

    with pytest.raises(ValidationError):
        PromptVersion.model_validate("1.0")


def test_deterministic_fingerprint_and_immutability() -> None:
    t1 = _sample_template("1.0.0")
    t2 = _sample_template("1.0.0")
    assert t1.template_fingerprint == t2.template_fingerprint
    assert len(t1.template_fingerprint) == 64

    registry = PromptRegistry()
    registry.register(t1)
    fetched = registry.get("synthetic.registry_test", "1.0.0")
    with pytest.raises(ValidationError):
        fetched.version = "2.0.0"  # type: ignore[misc]


def test_registry_rejects_undeclared_placeholders_and_bad_syntax() -> None:
    registry = PromptRegistry()

    undeclared = PromptTemplate(
        prompt_id="synthetic.bad_placeholder",
        version="1.0.0",
        name="Bad",
        description="Undeclared placeholder.",
        system_instruction_template="System prompt.",
        user_message_template="Missing declaration: {undeclared_var}",
        required_variables=(),
    )
    with pytest.raises(InvalidPromptTemplateError, match="Undeclared"):
        registry.register(undeclared)

    traversal = PromptTemplate(
        prompt_id="synthetic.bad_traversal",
        version="1.0.0",
        name="Bad Traversal",
        description="Attribute traversal placeholder.",
        system_instruction_template="System prompt.",
        user_message_template="Bad: {payload.attr}",
        required_variables=(
            PromptVariableDefinition(
                name="payload",
                var_type=PromptVariableType.STRING,
                trust_level=PromptVariableTrustLevel.UNTRUSTED,
                required=True,
            ),
        ),
    )
    with pytest.raises(InvalidPromptTemplateError):
        registry.register(traversal)
