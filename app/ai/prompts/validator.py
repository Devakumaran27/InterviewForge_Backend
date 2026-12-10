"""Strict template placeholder and variable validation for prompt rendering."""

from __future__ import annotations

import json
import math
import re
import string
from typing import Any

from app.ai.prompts.exceptions import (
    InvalidPromptTemplateError,
    InvalidPromptVariableError,
    MissingPromptVariableError,
    PromptSizeExceededError,
    PromptTrustViolationError,
    UnexpectedPromptVariableError,
)
from app.schemas.prompt import (
    PromptTemplate,
    PromptVariableDefinition,
    PromptVariableTrustLevel,
    PromptVariableType,
)

_PLACEHOLDER_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_FORMATTER = string.Formatter()


def extract_template_placeholders(
    template_text: str,
    *,
    prompt_id: str | None = None,
    section: str = "template",
) -> set[str]:
    """Extract and validate simple {identifier} placeholders using string.Formatter."""
    placeholders: set[str] = set()
    try:
        parsed = list(_FORMATTER.parse(template_text))
    except ValueError as exc:
        raise InvalidPromptTemplateError(
            f"Malformed placeholder syntax in {section}.",
            prompt_id=prompt_id,
        ) from exc

    for _literal_text, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if conversion is not None or format_spec:
            raise InvalidPromptTemplateError(
                f"Format specs and conversions are forbidden in {section} placeholders.",
                prompt_id=prompt_id,
            )
        if not field_name or not _PLACEHOLDER_NAME_PATTERN.match(field_name):
            raise InvalidPromptTemplateError(
                f"Unsupported placeholder '{field_name}' in {section}; only simple lowercase identifiers are allowed.",
                prompt_id=prompt_id,
            )
        placeholders.add(field_name)

    return placeholders


def validate_template_definition(template: PromptTemplate) -> None:
    """Validate placeholder declarations and trust boundaries at registration time."""
    req_names = {v.name for v in template.required_variables}
    opt_names = {v.name for v in template.optional_variables}
    overlap = req_names & opt_names
    if overlap:
        raise InvalidPromptTemplateError(
            f"Variables declared in both required and optional lists: {sorted(overlap)}.",
            prompt_id=template.prompt_id,
        )

    for v in template.required_variables:
        if not v.required:
            raise InvalidPromptTemplateError(
                f"Variable '{v.name}' in required_variables must have required=True.",
                prompt_id=template.prompt_id,
            )
    for v in template.optional_variables:
        if v.required:
            raise InvalidPromptTemplateError(
                f"Variable '{v.name}' in optional_variables must have required=False.",
                prompt_id=template.prompt_id,
            )

    declared = template.all_variables()
    system_placeholders = extract_template_placeholders(
        template.system_instruction_template,
        prompt_id=template.prompt_id,
        section="system_instruction_template",
    )
    user_placeholders = extract_template_placeholders(
        template.user_message_template,
        prompt_id=template.prompt_id,
        section="user_message_template",
    )

    undeclared_system = system_placeholders - set(declared.keys())
    if undeclared_system:
        raise InvalidPromptTemplateError(
            f"Undeclared placeholders in system_instruction_template: {sorted(undeclared_system)}.",
            prompt_id=template.prompt_id,
        )

    undeclared_user = user_placeholders - set(declared.keys())
    if undeclared_user:
        raise InvalidPromptTemplateError(
            f"Undeclared placeholders in user_message_template: {sorted(undeclared_user)}.",
            prompt_id=template.prompt_id,
        )

    # Untrusted variables must never be interpolated into trusted system instructions.
    for name in system_placeholders:
        if declared[name].trust_level != PromptVariableTrustLevel.TRUSTED:
            raise PromptTrustViolationError(
                f"Untrusted variable '{name}' cannot be placed in system_instruction_template.",
                prompt_id=template.prompt_id,
            )


class PromptVariableValidator:
    """Strict runtime validator for prompt template input variables."""

    def validate(
        self,
        template: PromptTemplate,
        variables: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate supplied variables against template definitions without coercion."""
        if not isinstance(variables, dict):
            raise InvalidPromptVariableError(
                "Prompt variables must be provided as a dictionary.",
                prompt_id=template.prompt_id,
            )

        declared = template.all_variables()
        unexpected = sorted(set(variables.keys()) - set(declared.keys()))
        if unexpected:
            raise UnexpectedPromptVariableError(
                f"Unexpected prompt variable(s): {', '.join(unexpected)}.",
                prompt_id=template.prompt_id,
            )

        missing = [
            v.name
            for v in template.required_variables
            if v.name not in variables or variables[v.name] is None
        ]
        if missing:
            raise MissingPromptVariableError(
                f"Missing required prompt variable(s): {', '.join(sorted(missing))}.",
                prompt_id=template.prompt_id,
            )

        resolved: dict[str, Any] = {}
        for name, defn in declared.items():
            if name not in variables or variables[name] is None:
                if defn.default_value is not None:
                    self._validate_value(defn, defn.default_value, template.prompt_id)
                    resolved[name] = defn.default_value
                else:
                    resolved[name] = None
                continue

            value = variables[name]
            self._validate_value(defn, value, template.prompt_id)
            resolved[name] = value

        try:
            serialized_bytes = len(
                json.dumps(resolved, ensure_ascii=True, allow_nan=False).encode("utf-8")
            )
        except (TypeError, ValueError) as exc:
            raise InvalidPromptVariableError(
                "Prompt variables contain non-JSON-serializable or non-finite values.",
                prompt_id=template.prompt_id,
            ) from exc

        if serialized_bytes > template.max_rendered_bytes:
            raise PromptSizeExceededError(
                f"Serialized prompt variables ({serialized_bytes} bytes) exceed limit ({template.max_rendered_bytes} bytes).",
                prompt_id=template.prompt_id,
            )

        return resolved

    def _validate_value(
        self,
        defn: PromptVariableDefinition,
        value: Any,
        prompt_id: str,
    ) -> None:
        vtype = defn.var_type
        if vtype == PromptVariableType.STRING:
            if not isinstance(value, str):
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must be a string.",
                    prompt_id=prompt_id,
                )
            if not defn.allow_empty and not value.strip():
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must not be empty or blank.",
                    prompt_id=prompt_id,
                )
            if len(value) > defn.max_length:
                raise PromptSizeExceededError(
                    f"Variable '{defn.name}' exceeds max_length ({defn.max_length}).",
                    prompt_id=prompt_id,
                )
        elif vtype == PromptVariableType.INTEGER:
            if not isinstance(value, int) or isinstance(value, bool):
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must be an integer.",
                    prompt_id=prompt_id,
                )
        elif vtype == PromptVariableType.FLOAT:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must be a finite number.",
                    prompt_id=prompt_id,
                )
            if not math.isfinite(float(value)):
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must be finite (NaN/Infinity forbidden).",
                    prompt_id=prompt_id,
                )
        elif vtype == PromptVariableType.BOOLEAN:
            if not isinstance(value, bool):
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must be a boolean.",
                    prompt_id=prompt_id,
                )
        elif vtype == PromptVariableType.LIST:
            if not isinstance(value, list):
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must be a list.",
                    prompt_id=prompt_id,
                )
            if not defn.allow_empty and defn.required and len(value) == 0:
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must not be an empty list.",
                    prompt_id=prompt_id,
                )
            if len(value) > defn.max_items:
                raise PromptSizeExceededError(
                    f"Variable '{defn.name}' exceeds max_items ({defn.max_items}).",
                    prompt_id=prompt_id,
                )
            self._validate_nested_container(
                value, defn=defn, prompt_id=prompt_id, depth=1
            )
        elif vtype == PromptVariableType.OBJECT:
            if not isinstance(value, dict):
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must be a JSON object/dict.",
                    prompt_id=prompt_id,
                )
            if not defn.allow_empty and defn.required and len(value) == 0:
                raise InvalidPromptVariableError(
                    f"Variable '{defn.name}' must not be an empty object.",
                    prompt_id=prompt_id,
                )
            if len(value) > defn.max_items:
                raise PromptSizeExceededError(
                    f"Variable '{defn.name}' exceeds max_items ({defn.max_items}).",
                    prompt_id=prompt_id,
                )
            self._validate_nested_container(
                value, defn=defn, prompt_id=prompt_id, depth=1
            )

    def _validate_nested_container(
        self,
        container: Any,
        *,
        defn: PromptVariableDefinition,
        prompt_id: str,
        depth: int,
    ) -> None:
        if depth > defn.max_depth:
            raise InvalidPromptVariableError(
                f"Variable '{defn.name}' exceeds maximum nesting depth ({defn.max_depth}).",
                prompt_id=prompt_id,
            )
        if isinstance(container, list):
            if len(container) > defn.max_items:
                raise PromptSizeExceededError(
                    f"Nested list in '{defn.name}' exceeds max_items ({defn.max_items}).",
                    prompt_id=prompt_id,
                )
            for item in container:
                self._validate_nested_scalar_or_container(
                    item, defn=defn, prompt_id=prompt_id, depth=depth
                )
        elif isinstance(container, dict):
            if len(container) > defn.max_items:
                raise PromptSizeExceededError(
                    f"Nested object in '{defn.name}' exceeds max_items ({defn.max_items}).",
                    prompt_id=prompt_id,
                )
            for k, v in container.items():
                if not isinstance(k, str):
                    raise InvalidPromptVariableError(
                        f"Object keys in '{defn.name}' must be strings.",
                        prompt_id=prompt_id,
                    )
                self._validate_nested_scalar_or_container(
                    v, defn=defn, prompt_id=prompt_id, depth=depth
                )

    def _validate_nested_scalar_or_container(
        self,
        val: Any,
        *,
        defn: PromptVariableDefinition,
        prompt_id: str,
        depth: int,
    ) -> None:
        if val is None or isinstance(val, (str, bool, int)):
            if isinstance(val, str) and len(val) > defn.max_length:
                raise PromptSizeExceededError(
                    f"Nested string in '{defn.name}' exceeds max_length ({defn.max_length}).",
                    prompt_id=prompt_id,
                )
            return
        if isinstance(val, float):
            if not math.isfinite(val):
                raise InvalidPromptVariableError(
                    f"Non-finite float in '{defn.name}' is forbidden.",
                    prompt_id=prompt_id,
                )
            return
        if isinstance(val, (list, dict)):
            self._validate_nested_container(
                val, defn=defn, prompt_id=prompt_id, depth=depth + 1
            )
            return
        raise InvalidPromptVariableError(
            f"Unsupported nested value type in '{defn.name}'.",
            prompt_id=prompt_id,
        )
