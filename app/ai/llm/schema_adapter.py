"""Provider-compatible Pydantic-to-Gemini JSON Schema adaptation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from app.ai.llm.exceptions import LLMSchemaUnsupportedError
from app.schemas.llm import LLMProviderName

_SUPPORTED_JSON_SCHEMA_KEYWORDS = frozenset(
    {
        "$id",
        "$defs",
        "$ref",
        "$anchor",
        "type",
        "format",
        "title",
        "description",
        "enum",
        "items",
        "prefixItems",
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
        "anyOf",
        "oneOf",
        "properties",
        "additionalProperties",
        "required",
        "propertyOrdering",
    }
)

# Application-side Pydantic validation still enforces these constraints strictly,
# even though Gemini response_json_schema does not accept them directly.
_STRIPPABLE_APPLICATION_ONLY_KEYWORDS = frozenset(
    {
        "default",
        "minLength",
        "maxLength",
        "pattern",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "examples",
    }
)

_UNSUPPORTED_COMPLEX_KEYWORDS = frozenset(
    {
        "not",
        "if",
        "then",
        "else",
        "patternProperties",
        "dependentSchemas",
        "unevaluatedProperties",
        "contains",
    }
)


@dataclass(frozen=True)
class AdaptedGeminiSchema:
    """Result of adapting a trusted Pydantic BaseModel for Gemini response_json_schema."""

    schema_name: str
    json_schema: dict[str, Any]
    stripped_constraints: tuple[str, ...]
    strategy: str = "response_json_schema"


class GeminiSchemaAdapter:
    """Translates trusted Pydantic BaseModel classes into Gemini response_json_schema."""

    STRATEGY_NAME = "response_json_schema"

    def __init__(self, *, max_depth: int = 10, max_properties: int = 100) -> None:
        self._max_depth = max_depth
        self._max_properties = max_properties

    def adapt_model(self, model_cls: type[BaseModel]) -> AdaptedGeminiSchema:
        """Validate and translate a Pydantic BaseModel without mutating its original schema."""
        if not (isinstance(model_cls, type) and issubclass(model_cls, BaseModel)):
            raise LLMSchemaUnsupportedError(
                "Structured output schema must be a trusted Pydantic BaseModel subclass.",
                provider=LLMProviderName.GEMINI.value,
            )

        if model_cls.model_config.get("extra") != "forbid":
            raise LLMSchemaUnsupportedError(
                f"Structured output model '{model_cls.__name__}' must configure extra='forbid'.",
                provider=LLMProviderName.GEMINI.value,
            )

        raw_schema = copy.deepcopy(model_cls.model_json_schema())
        raw_defs = raw_schema.get("$defs")
        defs_map: dict[str, Any] = raw_defs if isinstance(raw_defs, dict) else {}

        stripped: list[str] = []
        property_count = {"count": 0}
        adapted = self._adapt_node(
            raw_schema,
            defs_map=defs_map,
            depth=0,
            active_refs=frozenset(),
            stripped=stripped,
            property_count=property_count,
        )

        if "$defs" in raw_schema:
            adapted_defs: dict[str, Any] = {}
            for def_name, def_schema in defs_map.items():
                if not isinstance(def_schema, dict):
                    raise LLMSchemaUnsupportedError(
                        f"Invalid $defs entry '{def_name}'.",
                        provider=LLMProviderName.GEMINI.value,
                    )
                adapted_defs[def_name] = self._adapt_node(
                    def_schema,
                    defs_map=defs_map,
                    depth=1,
                    active_refs=frozenset({f"#/$defs/{def_name}"}),
                    stripped=stripped,
                    property_count=property_count,
                )
            adapted["$defs"] = adapted_defs

        return AdaptedGeminiSchema(
            schema_name=model_cls.__name__,
            json_schema=adapted,
            stripped_constraints=tuple(sorted(set(stripped))),
            strategy=self.STRATEGY_NAME,
        )

    def _adapt_ref_node(
        self,
        node: dict[str, Any],
        *,
        defs_map: dict[str, Any],
        depth: int,
        active_refs: frozenset[str],
        stripped: list[str],
        property_count: dict[str, int],
    ) -> dict[str, Any]:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
            raise LLMSchemaUnsupportedError(
                "Remote or non-local '$ref' schema references are forbidden.",
                provider=LLMProviderName.GEMINI.value,
            )
        def_key = ref[len("#/$defs/") :]
        if def_key not in defs_map:
            raise LLMSchemaUnsupportedError(
                f"Unresolved local schema reference '{ref}'.",
                provider=LLMProviderName.GEMINI.value,
            )
        if ref in active_refs:
            raise LLMSchemaUnsupportedError(
                f"Recursive schema reference detected ('{ref}').",
                provider=LLMProviderName.GEMINI.value,
            )
        self._adapt_node(
            defs_map[def_key],
            defs_map=defs_map,
            depth=depth + 1,
            active_refs=active_refs | {ref},
            stripped=stripped,
            property_count=property_count,
        )
        return {k: v for k, v in node.items() if k.startswith("$")}

    def _adapt_properties_map(
        self,
        value: Any,
        *,
        defs_map: dict[str, Any],
        depth: int,
        active_refs: frozenset[str],
        stripped: list[str],
        property_count: dict[str, int],
    ) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise LLMSchemaUnsupportedError(
                "Invalid 'properties' mapping in response schema.",
                provider=LLMProviderName.GEMINI.value,
            )
        adapted_props: dict[str, Any] = {}
        for prop_name, prop_schema in value.items():
            property_count["count"] += 1
            if property_count["count"] > self._max_properties:
                raise LLMSchemaUnsupportedError(
                    f"Response schema exceeds maximum property count of {self._max_properties}.",
                    provider=LLMProviderName.GEMINI.value,
                )
            if not isinstance(prop_schema, dict):
                raise LLMSchemaUnsupportedError(
                    f"Invalid schema for property '{prop_name}'.",
                    provider=LLMProviderName.GEMINI.value,
                )
            adapted_props[prop_name] = self._adapt_node(
                prop_schema,
                defs_map=defs_map,
                depth=depth + 1,
                active_refs=active_refs,
                stripped=stripped,
                property_count=property_count,
            )
        return adapted_props

    def _adapt_node(
        self,
        node: dict[str, Any],
        *,
        defs_map: dict[str, Any],
        depth: int,
        active_refs: frozenset[str],
        stripped: list[str],
        property_count: dict[str, int],
    ) -> dict[str, Any]:
        if depth > self._max_depth:
            raise LLMSchemaUnsupportedError(
                f"Response schema exceeds maximum nesting depth of {self._max_depth}.",
                provider=LLMProviderName.GEMINI.value,
            )
        for unsupported in _UNSUPPORTED_COMPLEX_KEYWORDS:
            if unsupported in node:
                raise LLMSchemaUnsupportedError(
                    f"Unsupported JSON Schema keyword '{unsupported}'.",
                    provider=LLMProviderName.GEMINI.value,
                )
        if "allOf" in node:
            all_of = node["allOf"]
            if not isinstance(all_of, list) or len(all_of) != 1 or not isinstance(all_of[0], dict):
                raise LLMSchemaUnsupportedError(
                    "Multi-branch 'allOf' schemas are not supported for Gemini structured output.",
                    provider=LLMProviderName.GEMINI.value,
                )
            node = {**{k: v for k, v in node.items() if k != "allOf"}, **all_of[0]}
        if "$ref" in node:
            return self._adapt_ref_node(
                node, defs_map=defs_map, depth=depth, active_refs=active_refs,
                stripped=stripped, property_count=property_count,
            )

        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "$defs":
                continue
            if key == "const":
                if not isinstance(value, (str, int, float)):
                    raise LLMSchemaUnsupportedError(
                        "Unsupported non-primitive 'const' value in response schema.",
                        provider=LLMProviderName.GEMINI.value,
                    )
                out["enum"] = [value]
                continue
            if key in _STRIPPABLE_APPLICATION_ONLY_KEYWORDS:
                stripped.append(key)
                continue
            if key not in _SUPPORTED_JSON_SCHEMA_KEYWORDS:
                raise LLMSchemaUnsupportedError(
                    f"Unsupported JSON Schema keyword '{key}'.",
                    provider=LLMProviderName.GEMINI.value,
                )
            if key == "properties":
                out["properties"] = self._adapt_properties_map(
                    value, defs_map=defs_map, depth=depth, active_refs=active_refs,
                    stripped=stripped, property_count=property_count,
                )
            elif key == "items":
                if not isinstance(value, dict):
                    raise LLMSchemaUnsupportedError(
                        "Tuple-style 'items' list is not supported; use 'prefixItems' or dict.",
                        provider=LLMProviderName.GEMINI.value,
                    )
                out["items"] = self._adapt_node(
                    value, defs_map=defs_map, depth=depth + 1, active_refs=active_refs,
                    stripped=stripped, property_count=property_count,
                )
            elif key in ("anyOf", "oneOf", "prefixItems"):
                if not isinstance(value, list):
                    raise LLMSchemaUnsupportedError(
                        f"Invalid '{key}' list in response schema.",
                        provider=LLMProviderName.GEMINI.value,
                    )
                out[key] = [
                    self._adapt_node(
                        item, defs_map=defs_map, depth=depth + 1, active_refs=active_refs,
                        stripped=stripped, property_count=property_count,
                    ) if isinstance(item, dict) else item
                    for item in value
                ]
            else:
                out[key] = value

        if out.get("type") == "object" and "additionalProperties" not in out:
            out["additionalProperties"] = False
        return out
