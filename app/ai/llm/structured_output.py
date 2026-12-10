"""Strict JSON parser and Pydantic validator for structured LLM outputs."""

from __future__ import annotations

import json
import typing
from typing import Any, TypeVar, get_args, get_origin

from pydantic import BaseModel, ValidationError

from app.ai.llm.exceptions import (
    LLMDuplicateJSONKeyError,
    LLMEmptyResponseError,
    LLMInvalidJSONError,
    LLMPydanticValidationError,
    LLMResponseSizeExceededError,
    LLMSchemaUnsupportedError,
)
from app.schemas.llm import LLMProviderName

ParsedModelT = TypeVar("ParsedModelT", bound=BaseModel)

DEFAULT_MAX_RESPONSE_BYTES = 256 * 1024  # 256 KiB
DEFAULT_MAX_JSON_DEPTH = 20


def _check_json_depth(value: Any, max_depth: int, depth: int = 0) -> None:
    if depth > max_depth:
        raise LLMInvalidJSONError(
            f"Structured JSON exceeds maximum nesting depth of {max_depth}."
        )
    if isinstance(value, dict):
        for v in value.values():
            _check_json_depth(v, max_depth, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_json_depth(item, max_depth, depth + 1)


def _reject_nonstandard_constant(constant: str) -> Any:
    raise LLMInvalidJSONError(
        f"Nonstandard JSON constant '{constant}' is not permitted."
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LLMDuplicateJSONKeyError(
                f"Duplicate JSON object key '{key}' is not permitted."
            )
        result[key] = value
    return result


def _validate_extra_forbid_recursive(
    model_cls: type[BaseModel],
    visited: set[type[BaseModel]],
) -> None:
    if model_cls in visited:
        return
    visited.add(model_cls)

    if model_cls.model_config.get("extra") != "forbid":
        raise LLMSchemaUnsupportedError(
            f"Structured output model '{model_cls.__name__}' must configure extra='forbid'."
        )

    for field_info in model_cls.model_fields.values():
        _inspect_annotation_for_models(field_info.annotation, visited)


def _inspect_annotation_for_models(
    annotation: Any, visited: set[type[BaseModel]]
) -> None:
    if annotation is None:
        return
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        _validate_extra_forbid_recursive(annotation, visited)
        return
    origin = get_origin(annotation)
    if origin is not None:
        for arg in get_args(annotation):
            if arg is not typing.Any and arg is not type(None):
                _inspect_annotation_for_models(arg, visited)


class StructuredOutputParser:
    """Strict, deterministic JSON parser and Pydantic v2 validator.

    Parsing policy:
    - Accepts valid standards-compliant JSON with optional surrounding whitespace.
    - Enforces bounded UTF-8 byte size.
    - Rejects empty/whitespace output, markdown code fences, explanatory prose,
      multiple concatenated JSON objects, truncated JSON, duplicate keys, and
      nonstandard numeric constants (NaN, Infinity, -Infinity).
    - Requires extra='forbid' on the target Pydantic model and nested BaseModels.
    - Validates with Pydantic JSON-mode strict=True to prevent unintended coercion.
    - Sanitizes validation errors to avoid leaking rejected input values.
    """

    def __init__(
        self,
        *,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_json_depth: int = DEFAULT_MAX_JSON_DEPTH,
    ) -> None:
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive.")
        if max_json_depth <= 0:
            raise ValueError("max_json_depth must be positive.")
        self._max_response_bytes = max_response_bytes
        self._max_json_depth = max_json_depth

    def parse(
        self,
        raw_text: str,
        response_model: type[ParsedModelT],
        *,
        provider: str | None = LLMProviderName.GEMINI.value,
        max_bytes: int | None = None,
    ) -> ParsedModelT:
        """Parse and strictly validate JSON text against a trusted Pydantic model."""
        if not (isinstance(response_model, type) and issubclass(response_model, BaseModel)):
            raise LLMSchemaUnsupportedError(
                "response_model must be a trusted Pydantic BaseModel subclass.",
                provider=provider,
            )

        _validate_extra_forbid_recursive(response_model, set())

        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMEmptyResponseError(
                "Structured output response text is empty.",
                provider=provider,
            )

        byte_limit = max_bytes if max_bytes is not None else self._max_response_bytes
        encoded_size = len(raw_text.encode("utf-8"))
        if encoded_size > byte_limit:
            raise LLMResponseSizeExceededError(
                f"Structured output size ({encoded_size} bytes) exceeds limit ({byte_limit} bytes).",
                provider=provider,
            )

        stripped = raw_text.strip()
        if "```" in stripped and (
            stripped.startswith("```") or stripped.endswith("```")
        ):
            raise LLMInvalidJSONError(
                "Markdown code fences are not permitted in structured JSON responses.",
                provider=provider,
            )

        if not stripped.startswith("{") or not stripped.endswith("}"):
            raise LLMInvalidJSONError(
                "Structured JSON response must be a single JSON object without surrounding prose.",
                provider=provider,
            )

        try:
            parsed_obj = json.loads(
                stripped,
                parse_constant=_reject_nonstandard_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except (LLMInvalidJSONError, LLMDuplicateJSONKeyError):
            raise
        except json.JSONDecodeError as exc:
            raise LLMInvalidJSONError(
                f"Malformed or incomplete JSON at line {exc.lineno}, column {exc.colno}.",
                provider=provider,
            ) from exc

        if not isinstance(parsed_obj, dict):
            raise LLMInvalidJSONError(
                f"Expected JSON object root, got {type(parsed_obj).__name__}.",
                provider=provider,
            )

        _check_json_depth(parsed_obj, self._max_json_depth)

        try:
            return response_model.model_validate_json(stripped, strict=True)
        except ValidationError as exc:
            locations = [
                f"{'.'.join(str(part) for part in err.get('loc', ())) or '<root>'} ({err.get('type', 'validation_error')})"
                for err in exc.errors(include_url=False, include_context=False)
            ]
            summary = "; ".join(locations[:5])
            if len(locations) > 5:
                summary += f"; +{len(locations) - 5} more"
            raise LLMPydanticValidationError(
                f"Structured output failed strict Pydantic validation for {response_model.__name__}: {summary}.",
                provider=provider,
            ) from exc
