"""Automated unit tests for StructuredOutputParser (Task 14 & synthetic models)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from app.ai.llm import (
    LLMDuplicateJSONKeyError,
    LLMEmptyResponseError,
    LLMInvalidJSONError,
    LLMPydanticValidationError,
    LLMResponseSizeExceededError,
    LLMSchemaUnsupportedError,
    StructuredOutputParser,
)


class _TopicEnum(StrEnum):
    DATABASE = "database"
    SYSTEM_DESIGN = "system_design"


class _SyntheticClassificationModel(BaseModel):
    """Model A – Simple classification (synthetic verification only)."""

    model_config = ConfigDict(extra="forbid")

    category: Literal["technical", "behavioral", "conceptual"]
    topic: _TopicEnum = _TopicEnum.DATABASE
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str = Field(..., min_length=1, max_length=300)


class _SyntheticNestedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    weight: float = Field(..., ge=0.0, le=1.0)


class _SyntheticNestedModel(BaseModel):
    """Model B – Nested response (synthetic verification only)."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1)
    items: list[_SyntheticNestedItem] = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, str] | None = None


class _SyntheticAssessmentModel(BaseModel):
    """Model C – Assessment-like response (synthetic verification only)."""

    model_config = ConfigDict(extra="forbid")

    score: StrictInt = Field(..., ge=0, le=100)
    strengths: list[str] = Field(..., max_length=5)
    knowledge_gaps: list[str] = Field(..., max_length=5)
    next_action: Literal["advance", "probe_deeper", "redirect"]


class _MissingExtraForbidModel(BaseModel):
    value: str


def test_parser_accepts_valid_simple_nested_arrays_enums_optional_and_nullable() -> None:
    parser = StructuredOutputParser()

    simple = parser.parse(
        '  {"category": "technical", "topic": "system_design", "confidence": 0.92, "explanation": "Clear."}  ',
        _SyntheticClassificationModel,
    )
    assert simple.category == "technical"
    assert simple.topic == _TopicEnum.SYSTEM_DESIGN
    assert simple.confidence == 0.92

    nested = parser.parse(
        '{"title": "SQL Plan", "items": [{"name": "Indexes", "weight": 0.5}], "tags": ["pg"], "metadata": null}',
        _SyntheticNestedModel,
    )
    assert nested.title == "SQL Plan"
    assert len(nested.items) == 1
    assert nested.items[0].name == "Indexes"
    assert nested.metadata is None

    assessment = parser.parse(
        '{"score": 85, "strengths": ["Clear"], "knowledge_gaps": [], "next_action": "advance"}',
        _SyntheticAssessmentModel,
    )
    assert assessment.score == 85
    assert assessment.next_action == "advance"


@pytest.mark.parametrize(
    "bad_json",
    [
        "",
        "   \n\t  ",
    ],
)
def test_parser_rejects_empty_responses(bad_json: str) -> None:
    parser = StructuredOutputParser()
    with pytest.raises(LLMEmptyResponseError):
        parser.parse(bad_json, _SyntheticClassificationModel)


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"category": "technical",',
        '```json\n{"category": "technical", "confidence": 0.9, "explanation": "ok"}\n```',
        'Here is the JSON: {"category": "technical", "confidence": 0.9, "explanation": "ok"}',
        '{"category": "technical", "confidence": 0.9, "explanation": "ok"} trailing text',
        '{"category": "technical", "confidence": 0.9, "explanation": "ok"}{"category": "behavioral", "confidence": 0.8, "explanation": "ok2"}',
        '["not", "an", "object"]',
        '{"category": "technical", "confidence": NaN, "explanation": "ok"}',
        '{"category": "technical", "confidence": Infinity, "explanation": "ok"}',
    ],
)
def test_parser_rejects_malformed_fences_prose_multi_root_and_constants(bad_json: str) -> None:
    parser = StructuredOutputParser()
    with pytest.raises(LLMInvalidJSONError):
        parser.parse(bad_json, _SyntheticClassificationModel)


def test_parser_rejects_duplicate_keys_and_oversized_response() -> None:
    parser = StructuredOutputParser(max_response_bytes=120)

    with pytest.raises(LLMDuplicateJSONKeyError):
        parser.parse(
            '{"category": "technical", "category": "behavioral", "confidence": 0.5, "explanation": "dup"}',
            _SyntheticClassificationModel,
        )

    oversized = '{"category": "technical", "confidence": 0.5, "explanation": "' + ("x" * 200) + '"}'
    with pytest.raises(LLMResponseSizeExceededError):
        parser.parse(oversized, _SyntheticClassificationModel)


@pytest.mark.parametrize(
    ("model_cls", "payload"),
    [
        # Missing required field
        (_SyntheticClassificationModel, '{"category": "technical", "confidence": 0.9}'),
        # Unexpected top-level field
        (_SyntheticClassificationModel, '{"category": "technical", "confidence": 0.9, "explanation": "ok", "extra_key": 1}'),
        # Incorrect data type (string instead of strict int)
        (_SyntheticAssessmentModel, '{"score": "85", "strengths": [], "knowledge_gaps": [], "next_action": "advance"}'),
        # Out-of-range value
        (_SyntheticAssessmentModel, '{"score": 150, "strengths": [], "knowledge_gaps": [], "next_action": "advance"}'),
        # Invalid enum / Literal value
        (_SyntheticAssessmentModel, '{"score": 80, "strengths": [], "knowledge_gaps": [], "next_action": "skip_all"}'),
        # Nested unknown field
        (_SyntheticNestedModel, '{"title": "T", "items": [{"name": "A", "weight": 0.5, "unknown_nested": true}]}'),
    ],
)
def test_parser_rejects_pydantic_failures_with_sanitized_errors(
    model_cls: type[BaseModel], payload: str
) -> None:
    parser = StructuredOutputParser()
    with pytest.raises(LLMPydanticValidationError) as exc_info:
        parser.parse(payload, model_cls)
    # Must not echo raw rejected input values like 'skip_all' or 'unknown_nested'
    msg = str(exc_info.value)
    assert "skip_all" not in msg
    assert "150" not in msg


def test_parser_requires_extra_forbid_on_models() -> None:
    parser = StructuredOutputParser()
    with pytest.raises(LLMSchemaUnsupportedError):
        parser.parse('{"value": "ok"}', _MissingExtraForbidModel)
