"""Deterministic, single-pass safe prompt renderer with trust-boundary escaping."""

from __future__ import annotations

import html
import json
import logging
import string
import time
from typing import Any

from app.ai.prompts.exceptions import (
    PromptRenderError,
    PromptSizeExceededError,
    PromptServiceError,
)
from app.ai.prompts.validator import (
    PromptVariableValidator,
    validate_template_definition,
)
from app.ai.rag.token_counter import TokenCounter
from app.schemas.llm import LLMMessage, LLMMessageRole
from app.schemas.prompt import (
    PromptRenderMetrics,
    PromptTemplate,
    PromptVariableDefinition,
    PromptVariableTrustLevel,
    RenderedPrompt,
)

logger = logging.getLogger(__name__)
_FORMATTER = string.Formatter()


def serialize_untrusted_value(
    value: Any,
    defn: PromptVariableDefinition,
) -> str:
    """Serialize and escape untrusted data inside XML-style boundary delimiters.

    Delimiters are a structural aid only, not a complete prompt-injection defense.
    """
    if value is None:
        raw_text = ""
    elif isinstance(value, str):
        raw_text = value
    else:
        raw_text = json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True)

    escaped = html.escape(raw_text, quote=False)
    tag = defn.untrusted_tag or f"untrusted_{defn.name}"
    return f"<{tag}>\n{escaped}\n</{tag}>"


def serialize_trusted_value(value: Any) -> str:
    """Serialize trusted server-controlled values deterministically."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True)


class PromptRenderer:
    """Single-pass deterministic renderer enforcing trust separation and size limits."""

    def __init__(
        self,
        *,
        validator: PromptVariableValidator | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self._validator = validator or PromptVariableValidator()
        self._token_counter = token_counter or TokenCounter()
        self.last_render_metrics: PromptRenderMetrics | None = None

    def _serialize_variables(
        self,
        template: PromptTemplate,
        resolved: dict[str, Any],
    ) -> dict[str, str]:
        serialized: dict[str, str] = {}
        for name, defn in template.all_variables().items():
            val = resolved.get(name)
            if defn.trust_level == PromptVariableTrustLevel.TRUSTED:
                serialized[name] = serialize_trusted_value(val)
            else:
                serialized[name] = serialize_untrusted_value(val, defn)
        return serialized

    def _build_rendered_output(
        self,
        template: PromptTemplate,
        *,
        system_text: str,
        user_text: str,
        variable_count: int,
        start: float,
    ) -> RenderedPrompt:
        rendered_bytes = len(system_text.encode("utf-8")) + len(user_text.encode("utf-8"))
        if rendered_bytes > template.max_rendered_bytes:
            raise PromptSizeExceededError(
                f"Rendered prompt size ({rendered_bytes} bytes) exceeds limit ({template.max_rendered_bytes} bytes).",
                prompt_id=template.prompt_id,
            )
        est_sys_tokens = self._token_counter.count_tokens(system_text)
        est_user_tokens = self._token_counter.count_tokens(user_text)
        est_total_tokens = est_sys_tokens + est_user_tokens
        if est_total_tokens > template.max_estimated_input_tokens:
            raise PromptSizeExceededError(
                f"Estimated input tokens ({est_total_tokens}) exceed limit ({template.max_estimated_input_tokens}).",
                prompt_id=template.prompt_id,
            )
        elapsed_ms = round((time.monotonic() - start) * 1000.0, 3)
        self.last_render_metrics = PromptRenderMetrics(
            prompt_id=template.prompt_id,
            prompt_version=template.version,
            template_fingerprint=template.template_fingerprint,
            purpose=template.purpose,
            render_duration_ms=elapsed_ms,
            variable_count=variable_count,
            estimated_system_tokens=est_sys_tokens,
            estimated_user_tokens=est_user_tokens,
            estimated_total_tokens=est_total_tokens,
            token_estimation_method=self._token_counter.method_name,
            is_exact_api_token_count=self._token_counter.is_exact_api_count,
            rendered_bytes=rendered_bytes,
            validation_passed=True,
        )
        logger.info(
            "Prompt rendered | prompt_id=%s version=%s fingerprint=%s purpose=%s duration_ms=%.2f vars=%d est_tokens=%d",
            template.prompt_id,
            template.version,
            template.template_fingerprint[:12],
            template.purpose.value,
            elapsed_ms,
            variable_count,
            est_total_tokens,
        )
        return RenderedPrompt(
            prompt_id=template.prompt_id,
            prompt_version=template.version,
            template_fingerprint=template.template_fingerprint,
            purpose=template.purpose,
            system_instruction=system_text,
            messages=(LLMMessage(role=LLMMessageRole.USER, content=user_text),),
            response_schema_name=template.response_schema_name,
            estimated_input_tokens=est_total_tokens,
            token_estimation_method=self._token_counter.method_name,
            is_exact_api_token_count=self._token_counter.is_exact_api_count,
            rendering_metadata={
                "estimated_system_tokens": est_sys_tokens,
                "estimated_user_tokens": est_user_tokens,
                "rendered_bytes": rendered_bytes,
            },
        )

    def render(
        self,
        template: PromptTemplate,
        variables: dict[str, Any],
    ) -> RenderedPrompt:
        """Validate variables and render a PromptTemplate in a single non-recursive pass."""
        start = time.monotonic()
        try:
            validate_template_definition(template)
            resolved = self._validator.validate(template, variables)
            serialized_values = self._serialize_variables(template, resolved)
            system_text = self._single_pass_substitute(
                template.system_instruction_template, serialized_values
            )
            user_text = self._single_pass_substitute(
                template.user_message_template, serialized_values
            )
            return self._build_rendered_output(
                template,
                system_text=system_text,
                user_text=user_text,
                variable_count=len(variables),
                start=start,
            )
        except PromptServiceError as exc:
            elapsed_ms = round((time.monotonic() - start) * 1000.0, 3)
            logger.warning(
                "Prompt render failed | prompt_id=%s version=%s fingerprint=%s purpose=%s duration_ms=%.2f error_category=%s",
                template.prompt_id,
                template.version,
                template.template_fingerprint[:12],
                template.purpose.value,
                elapsed_ms,
                type(exc).__name__,
            )
            raise
        except Exception as exc:
            raise PromptRenderError(
                f"Unexpected prompt rendering failure: {type(exc).__name__}.",
                prompt_id=template.prompt_id,
            ) from exc

    @staticmethod
    def _single_pass_substitute(
        template_text: str, values: dict[str, str]
    ) -> str:
        """Substitute placeholders in a single pass; substituted values are never re-parsed."""
        chunks: list[str] = []
        for literal_text, field_name, _format_spec, _conversion in _FORMATTER.parse(
            template_text
        ):
            if literal_text:
                chunks.append(literal_text)
            if field_name is not None:
                chunks.append(values[field_name])
        return "".join(chunks)
