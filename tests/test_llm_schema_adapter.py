"""Automated unit tests for GeminiSchemaAdapter (Task 15)."""

from __future__ import annotations

import copy
from enum import StrEnum
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field

from app.ai.llm import GeminiSchemaAdapter, LLMSchemaUnsupportedError


class _SampleEnum(StrEnum):
    LOW = "low"
    HIGH = "high"


class _ChildItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., min_length=1, max_length=50)
    priority: _SampleEnum


class _ComplexModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["fast", "accurate"]
    items: list[_ChildItem] = Field(..., min_length=1, max_length=5)
    optional_note: str | None = None
    score: int = Field(..., ge=0, le=100)


class _RecursiveNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    child: _RecursiveNode | None = None


class _NoExtraForbidModel(BaseModel):
    name: str


def test_adapter_handles_nested_arrays_enums_optional_nullable_and_immutability() -> None:
    original_snapshot = copy.deepcopy(_ComplexModel.model_json_schema())
    adapter = GeminiSchemaAdapter()
    adapted = adapter.adapt_model(_ComplexModel)

    assert adapted.strategy == "response_json_schema"
    assert adapted.schema_name == "_ComplexModel"
    assert adapted.json_schema["type"] == "object"
    assert adapted.json_schema["additionalProperties"] is False
    assert "$defs" in adapted.json_schema
    assert "_ChildItem" in adapted.json_schema["$defs"]
    assert "minLength" in adapted.stripped_constraints
    assert "maxLength" in adapted.stripped_constraints
    # Ensure original model schema was never mutated
    assert _ComplexModel.model_json_schema() == original_snapshot


def test_adapter_rejects_recursive_non_model_missing_forbid_and_deep_schemas() -> None:
    adapter = GeminiSchemaAdapter(max_depth=10)

    with pytest.raises(LLMSchemaUnsupportedError, match="Recursive"):
        adapter.adapt_model(_RecursiveNode)

    with pytest.raises(LLMSchemaUnsupportedError, match="extra='forbid'"):
        adapter.adapt_model(_NoExtraForbidModel)

    with pytest.raises(LLMSchemaUnsupportedError):
        adapter.adapt_model({"type": "object"})  # type: ignore[arg-type]

    shallow_adapter = GeminiSchemaAdapter(max_depth=1)
    with pytest.raises(LLMSchemaUnsupportedError, match="nesting depth"):
        shallow_adapter.adapt_model(_ComplexModel)


def test_adapter_rejects_remote_refs_and_unsupported_keywords() -> None:
    adapter = GeminiSchemaAdapter()
    with pytest.raises(LLMSchemaUnsupportedError, match="Remote"):
        adapter._adapt_node(
            {"$ref": "https://example.com/schema.json"},
            defs_map={},
            depth=0,
            active_refs=frozenset(),
            stripped=[],
            property_count={"count": 0},
        )

    with pytest.raises(LLMSchemaUnsupportedError, match="Unsupported JSON Schema keyword"):
        adapter._adapt_node(
            {"type": "object", "not": {"type": "string"}},
            defs_map={},
            depth=0,
            active_refs=frozenset(),
            stripped=[],
            property_count={"count": 0},
        )
