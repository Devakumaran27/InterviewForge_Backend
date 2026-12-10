"""Typed Pydantic schemas for versioned prompt templates, validation, and rendering."""

from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.llm import LLMGenerationPurpose, LLMMessage

PROMPT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+$")
SEMVER_PATTERN = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

PromptPurpose = LLMGenerationPurpose


class PromptVariableType(StrEnum):
    """Supported data types for prompt template variables."""

    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    LIST = "list"
    OBJECT = "object"


class PromptVariableTrustLevel(StrEnum):
    """Trust boundary classification for prompt variables."""

    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"


class PromptIdentifier(BaseModel):
    """Validated dotted prompt identifier (e.g. 'synthetic.summarization')."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: str = Field(..., min_length=3, max_length=120)

    @field_validator("value")
    @classmethod
    def validate_prompt_id(cls, val: str) -> str:
        cleaned = val.strip()
        if not PROMPT_ID_PATTERN.match(cleaned):
            raise ValueError(
                "Prompt identifier must be dotted lowercase snake_case (e.g. 'synthetic.summarization')."
            )
        return cleaned


class PromptVersion(BaseModel):
    """Semantic version (MAJOR.MINOR.PATCH) with numeric comparison support."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw: str = Field(..., min_length=5, max_length=32)
    major: int = Field(default=0, ge=0)
    minor: int = Field(default=0, ge=0)
    patch: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def parse_semver(cls, data: Any) -> Any:
        if isinstance(data, str):
            raw = data.strip()
        elif isinstance(data, dict):
            raw = str(data.get("raw", "")).strip()
        else:
            raise ValueError("PromptVersion must be a semantic version string or dict.")

        match = SEMVER_PATTERN.match(raw)
        if not match:
            raise ValueError(
                f"Invalid semantic version '{raw}'; expected MAJOR.MINOR.PATCH (e.g. '1.0.0')."
            )
        return {
            "raw": raw,
            "major": int(match.group(1)),
            "minor": int(match.group(2)),
            "patch": int(match.group(3)),
        }

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, PromptVersion):
            return NotImplemented
        return self.as_tuple() < other.as_tuple()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, PromptVersion):
            return NotImplemented
        return self.as_tuple() <= other.as_tuple()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, PromptVersion):
            return NotImplemented
        return self.as_tuple() > other.as_tuple()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, PromptVersion):
            return NotImplemented
        return self.as_tuple() >= other.as_tuple()

    def __str__(self) -> str:
        return self.raw


class PromptVariableDefinition(BaseModel):
    """Schema for a declared variable in a PromptTemplate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    var_type: PromptVariableType
    trust_level: PromptVariableTrustLevel = PromptVariableTrustLevel.UNTRUSTED
    required: bool = True
    default_value: Any = None
    allow_empty: bool = False
    max_length: int = Field(default=8000, ge=1, le=200000)
    max_items: int = Field(default=50, ge=1, le=500)
    max_depth: int = Field(default=5, ge=1, le=10)
    description: str = Field(default="", max_length=300)
    untrusted_tag: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$"
    )


class PromptMetadata(BaseModel):
    """Non-sensitive summary metadata for a registered PromptTemplate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_id: str
    version: str
    name: str
    description: str
    purpose: PromptPurpose
    template_fingerprint: str
    response_schema_name: str | None = None
    schema_version: str
    required_variables: tuple[str, ...]
    optional_variables: tuple[str, ...]


class PromptRenderMetrics(BaseModel):
    """Safe, non-sensitive telemetry for prompt rendering and token estimation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_id: str
    prompt_version: str
    template_fingerprint: str
    purpose: PromptPurpose
    render_duration_ms: float = Field(..., ge=0.0)
    variable_count: int = Field(..., ge=0)
    estimated_system_tokens: int = Field(..., ge=0)
    estimated_user_tokens: int = Field(..., ge=0)
    estimated_total_tokens: int = Field(..., ge=0)
    token_estimation_method: str
    is_exact_api_token_count: bool = False
    rendered_bytes: int = Field(..., ge=0)
    validation_passed: bool = True


class PromptTemplate(BaseModel):
    """Immutable, versioned, fingerprinted prompt template definition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_id: str = Field(..., min_length=3, max_length=120)
    version: str = Field(..., min_length=5, max_length=32)
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(..., min_length=1, max_length=500)
    purpose: PromptPurpose = PromptPurpose.GENERAL
    system_instruction_template: str = Field(..., min_length=1)
    user_message_template: str = Field(..., min_length=1)
    required_variables: tuple[PromptVariableDefinition, ...] = ()
    optional_variables: tuple[PromptVariableDefinition, ...] = ()
    response_schema_name: str | None = None
    max_rendered_bytes: int = Field(default=65536, ge=128, le=512000)
    max_estimated_input_tokens: int = Field(default=16384, ge=64, le=128000)
    schema_version: str = Field(default="1.0.0", min_length=1)
    template_fingerprint: str = ""

    @model_validator(mode="before")
    @classmethod
    def normalize_and_fingerprint(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        pid = PromptIdentifier(value=str(copied.get("prompt_id", ""))).value
        ver = PromptVersion.model_validate(str(copied.get("version", ""))).raw
        copied["prompt_id"] = pid
        copied["version"] = ver

        # Compute deterministic SHA-256 fingerprint from template content & metadata only.
        if not copied.get("template_fingerprint"):
            req_defs = [
                v.model_dump() if isinstance(v, BaseModel) else v
                for v in copied.get("required_variables", ())
            ]
            opt_defs = [
                v.model_dump() if isinstance(v, BaseModel) else v
                for v in copied.get("optional_variables", ())
            ]
            payload = {
                "prompt_id": pid,
                "version": ver,
                "purpose": str(copied.get("purpose", PromptPurpose.GENERAL.value)),
                "system_instruction_template": copied.get(
                    "system_instruction_template", ""
                ),
                "user_message_template": copied.get("user_message_template", ""),
                "required_variables": req_defs,
                "optional_variables": opt_defs,
                "response_schema_name": copied.get("response_schema_name"),
                "schema_version": copied.get("schema_version", "1.0.0"),
            }
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
            ).hexdigest()
            copied["template_fingerprint"] = digest
        return copied

    def all_variables(self) -> dict[str, PromptVariableDefinition]:
        """Return mapping of all declared variable names to their definitions."""
        combined: dict[str, PromptVariableDefinition] = {}
        for var in self.required_variables:
            combined[var.name] = var
        for var in self.optional_variables:
            combined[var.name] = var
        return combined

    def to_metadata(self) -> PromptMetadata:
        return PromptMetadata(
            prompt_id=self.prompt_id,
            version=self.version,
            name=self.name,
            description=self.description,
            purpose=self.purpose,
            template_fingerprint=self.template_fingerprint,
            response_schema_name=self.response_schema_name,
            schema_version=self.schema_version,
            required_variables=tuple(v.name for v in self.required_variables),
            optional_variables=tuple(v.name for v in self.optional_variables),
        )


class PromptRenderRequest(BaseModel):
    """Request to render a registered PromptTemplate with validated variables."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str = Field(..., min_length=3, max_length=120)
    version: str | None = None
    variables: dict[str, Any] = Field(default_factory=dict)


class RenderedPrompt(BaseModel):
    """Safely rendered prompt ready for LLMRequest conversion.

    Note: __repr__ / __str__ omit rendered message bodies to reduce accidental
    exposure of sensitive candidate/user data in debug logs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_id: str
    prompt_version: str
    template_fingerprint: str
    purpose: PromptPurpose
    system_instruction: str
    messages: tuple[LLMMessage, ...]
    response_schema_name: str | None = None
    estimated_input_tokens: int = Field(..., ge=0)
    token_estimation_method: str
    is_exact_api_token_count: bool = False
    rendering_metadata: dict[str, Any] = Field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"RenderedPrompt(prompt_id={self.prompt_id!r}, "
            f"prompt_version={self.prompt_version!r}, "
            f"purpose={self.purpose.value!r}, "
            f"estimated_input_tokens={self.estimated_input_tokens})"
        )
