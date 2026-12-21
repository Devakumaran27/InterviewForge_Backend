"""Shared async OpenAI-compatible HTTP provider adapter using httpx."""

from __future__ import annotations

import copy
import json
import logging
import time
from typing import Any
from uuid import uuid4

import httpx
from pydantic import BaseModel

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.capabilities import ProviderCapabilityRegistry
from app.ai.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMLiveDisabledError,
    LLMModelNotFoundError,
    LLMPermissionError,
    LLMRateLimitError,
    LLMResponseValidationError,
    LLMSchemaUnsupportedError,
    LLMServiceError,
    LLMTimeoutError,
    LLMTransientError,
    LLMTruncatedResponseError,
)
from app.ai.llm.retry_manager import parse_retry_after_header
from app.ai.llm.structured_output import StructuredOutputParser
from app.schemas.llm import (
    LLMFinishReason,
    LLMModelInfo,
    LLMProviderName,
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMToolCall,
    LLMToolRequest,
    LLMToolResponse,
    LLMUsage,
)

logger = logging.getLogger(__name__)


def _normalize_finish_reason(raw_reason: str | None) -> LLMFinishReason:
    mapping = {
        "stop": LLMFinishReason.STOP,
        "length": LLMFinishReason.MAX_TOKENS,
        "tool_calls": LLMFinishReason.TOOL_CALLS,
        "function_call": LLMFinishReason.TOOL_CALLS,
        "content_filter": LLMFinishReason.SAFETY,
    }
    return mapping.get((raw_reason or "").strip().lower(), LLMFinishReason.UNKNOWN)


def _extract_usage(payload: dict[str, Any]) -> LLMUsage:
    raw = payload.get("usage")
    if not isinstance(raw, dict):
        return LLMUsage()
    return LLMUsage(
        prompt_tokens=raw.get("prompt_tokens") if isinstance(raw.get("prompt_tokens"), int) else None,
        completion_tokens=raw.get("completion_tokens") if isinstance(raw.get("completion_tokens"), int) else None,
        total_tokens=raw.get("total_tokens") if isinstance(raw.get("total_tokens"), int) else None,
    )


_STRICT_UNSUPPORTED_KEYWORDS = frozenset(
    {"not", "if", "then", "else", "patternProperties", "dependentSchemas", "unevaluatedProperties", "contains", "oneOf"}
)
_STRICT_STRIP_KEYWORDS = frozenset(
    {
        "default", "minLength", "maxLength", "pattern", "format",
        "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
        "minItems", "maxItems", "minimum", "maximum", "examples", "title",
    }
)


def _extract_schema_dict(schema: dict[str, Any] | type[BaseModel]) -> dict[str, Any]:
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return copy.deepcopy(schema.model_json_schema())
    return copy.deepcopy(dict(schema))


def _normalize_strict_node(
    node: Any, *, defs_map: dict[str, Any], depth: int, active_refs: frozenset[str], provider_val: str
) -> Any:
    if depth > 10:
        raise LLMSchemaUnsupportedError("Schema exceeds max depth for strict mode.", provider=provider_val)
    if not isinstance(node, dict):
        return node
    for kw in _STRICT_UNSUPPORTED_KEYWORDS:
        if kw in node:
            raise LLMSchemaUnsupportedError(f"Unsupported strict schema keyword '{kw}'.", provider=provider_val)
    if "$ref" in node:
        ref = str(node["$ref"])
        prefix = "#/$defs/"
        if not ref.startswith(prefix) or ref in active_refs:
            raise LLMSchemaUnsupportedError(f"Unsupported or recursive $ref '{ref}'.", provider=provider_val)
        def_name = ref[len(prefix):]
        target = defs_map.get(def_name)
        if not isinstance(target, dict):
            raise LLMSchemaUnsupportedError(f"Unresolved $ref '{ref}'.", provider=provider_val)
        return _normalize_strict_node(
            target, defs_map=defs_map, depth=depth + 1, active_refs=active_refs | {ref}, provider_val=provider_val
        )
    if "allOf" in node and isinstance(node["allOf"], list) and len(node["allOf"]) == 1:
        merged = {k: v for k, v in node.items() if k != "allOf"}
        resolved = _normalize_strict_node(
            node["allOf"][0], defs_map=defs_map, depth=depth + 1, active_refs=active_refs, provider_val=provider_val
        )
        if isinstance(resolved, dict):
            merged = {**resolved, **{k: v for k, v in merged.items() if k not in _STRICT_STRIP_KEYWORDS}}
            return _normalize_strict_node(merged, defs_map=defs_map, depth=depth + 1, active_refs=active_refs, provider_val=provider_val)
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in _STRICT_STRIP_KEYWORDS or k == "$defs":
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {
                pk: _normalize_strict_node(pv, defs_map=defs_map, depth=depth + 1, active_refs=active_refs, provider_val=provider_val)
                for pk, pv in v.items()
            }
        elif k in {"items", "additionalProperties"} and isinstance(v, dict):
            out[k] = _normalize_strict_node(v, defs_map=defs_map, depth=depth + 1, active_refs=active_refs, provider_val=provider_val)
        elif k == "anyOf" and isinstance(v, list):
            out[k] = [_normalize_strict_node(x, defs_map=defs_map, depth=depth + 1, active_refs=active_refs, provider_val=provider_val) for x in v]
        else:
            out[k] = v
    if out.get("type") == "object" or "properties" in out:
        out["type"] = "object"
        out["additionalProperties"] = False
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(props.keys())
    return out


def _normalize_strict_json_schema(schema: dict[str, Any] | type[BaseModel], *, provider_val: str) -> dict[str, Any]:
    raw = _extract_schema_dict(schema)
    defs_map = raw.get("$defs") if isinstance(raw.get("$defs"), dict) else {}
    return _normalize_strict_node(raw, defs_map=defs_map, depth=0, active_refs=frozenset(), provider_val=provider_val)


def _map_http_status_error(
    status_code: int, provider_val: str, retry_after: float | None
) -> LLMServiceError:
    msg = f"Provider '{provider_val}' returned HTTP {status_code}."
    if status_code == 401:
        return LLMAuthenticationError(msg, provider=provider_val, status_code=status_code)
    if status_code == 403:
        return LLMPermissionError(msg, provider=provider_val, status_code=status_code)
    if status_code == 404:
        return LLMModelNotFoundError(msg, provider=provider_val, status_code=status_code)
    if status_code == 408:
        return LLMTimeoutError(msg, provider=provider_val, status_code=status_code)
    if status_code == 429:
        return LLMRateLimitError(msg, provider=provider_val, status_code=status_code, retry_after_seconds=retry_after)
    if status_code in {500, 502, 503, 504}:
        return LLMTransientError(msg, provider=provider_val, status_code=status_code)
    if status_code in {400, 422}:
        return LLMConfigurationError(msg, provider=provider_val, status_code=status_code)
    return LLMServiceError(msg, provider=provider_val, status_code=status_code)


class OpenAICompatibleHTTPProvider(BaseLLMProvider):
    """Async OpenAI-compatible chat-completions adapter with explicit timeouts and fail-closed gates."""

    def __init__(
        self,
        *,
        provider: LLMProviderName,
        endpoint_url: str,
        api_key: str | None,
        model: str,
        live_enabled: bool = False,
        timeout_seconds: float = 60.0,
        default_temperature: float = 0.2,
        default_max_output_tokens: int = 2048,
        capability_registry: ProviderCapabilityRegistry | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        cleaned_url = endpoint_url.strip()
        if not cleaned_url.startswith("https://"):
            raise LLMConfigurationError(
                "Provider endpoint URL must use HTTPS.", provider=provider.value
            )
        if not model.strip():
            raise LLMConfigurationError("Provider model must not be blank.", provider=provider.value)
        self._provider = provider
        self._endpoint_url = cleaned_url
        self._api_key = (api_key or "").strip()
        self._model = model.strip()
        self._live_enabled = live_enabled
        self._timeout_seconds = timeout_seconds
        self._default_temperature = default_temperature
        self._default_max_output_tokens = default_max_output_tokens
        self._capabilities = capability_registry or ProviderCapabilityRegistry()
        self._client = http_client
        self._owns_client = http_client is None
        self._closed = False
        self._parser = StructuredOutputParser()

    @property
    def provider_name(self) -> LLMProviderName:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model

    def get_model_info(self) -> LLMModelInfo:
        cap = self._capabilities.resolve(self._provider, self._model)
        return cap.to_model_info(is_live_capable=self._live_enabled)

    async def close(self) -> None:
        self._closed = True
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _ensure_ready(self, model: str | None = None) -> None:
        if self._closed:
            raise LLMConfigurationError("Provider client is already closed.", provider=self._provider.value)
        if not self._live_enabled and self._owns_client:
            raise LLMLiveDisabledError(
                f"Live execution for '{self._provider.value}' is disabled.",
                provider=self._provider.value,
            )
        if self._live_enabled and self._owns_client:
            cap = self._capabilities.resolve(self._provider, model or self._model)
            if not cap.account_verified:
                raise LLMLiveDisabledError(
                    f"Model '{cap.model}' is not account-verified for live execution.",
                    provider=self._provider.value,
                )
        if not self._api_key:
            raise LLMAuthenticationError(
                f"Missing API key for provider '{self._provider.value}'.",
                provider=self._provider.value,
            )

    def _get_client(self, timeout_s: float) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        timeout = httpx.Timeout(
            connect=min(10.0, timeout_s),
            read=timeout_s,
            write=min(15.0, timeout_s),
            pool=min(10.0, timeout_s),
        )
        self._client = httpx.AsyncClient(timeout=timeout, follow_redirects=False)
        return self._client

    def _build_base_payload(self, request: LLMRequest, model: str) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if request.system_instruction:
            messages.append({"role": "system", "content": request.system_instruction})
        for msg in request.messages:
            messages.append({"role": msg.role.value, "content": msg.content})
        return {
            "model": model,
            "messages": messages,
            "temperature": request.temperature if request.temperature is not None else self._default_temperature,
            "max_tokens": request.max_output_tokens or self._default_max_output_tokens,
        }

    async def _post_json(
        self, payload: dict[str, Any], *, timeout_s: float, model: str
    ) -> tuple[dict[str, Any], float, str]:
        self._ensure_ready(model)
        request_id = f"llm-{uuid4().hex[:12]}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
        }
        client = self._get_client(timeout_s)
        timeout = httpx.Timeout(
            connect=min(10.0, timeout_s), read=timeout_s, write=min(15.0, timeout_s), pool=min(10.0, timeout_s)
        )
        start = time.monotonic()
        try:
            resp = await client.post(self._endpoint_url, json=payload, headers=headers, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Provider '{self._provider.value}' request timed out.", provider=self._provider.value
            ) from exc
        except httpx.TransportError as exc:
            raise LLMTransientError(
                f"Provider '{self._provider.value}' connection failure.", provider=self._provider.value
            ) from exc
        latency_ms = round((time.monotonic() - start) * 1000.0, 2)
        if resp.status_code >= 400:
            retry_after = parse_retry_after_header(resp.headers.get("Retry-After"))
            logger.info(
                "Provider HTTP error",
                extra={"provider": self._provider.value, "model": model, "request_id": request_id, "status_code": resp.status_code, "duration_ms": latency_ms},
            )
            raise _map_http_status_error(resp.status_code, self._provider.value, retry_after)
        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMResponseValidationError(
                f"Provider '{self._provider.value}' returned non-JSON response.", provider=self._provider.value
            ) from exc
        if not isinstance(data, dict) or not isinstance(data.get("choices"), list) or not data["choices"]:
            raise LLMEmptyResponseError(
                f"Provider '{self._provider.value}' returned empty choices.", provider=self._provider.value
            )
        return data, latency_ms, str(data.get("id") or request_id)

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        model = request.model or self._model
        self._capabilities.validate_request(self._provider, model, request)
        payload = self._build_base_payload(request, model)
        data, latency_ms, req_id = await self._post_json(
            payload, timeout_s=request.timeout_seconds or self._timeout_seconds, model=model
        )
        choice = data["choices"][0]
        msg = choice.get("message") if isinstance(choice, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMEmptyResponseError(f"Provider '{self._provider.value}' returned empty content.", provider=self._provider.value)
        return LLMResponse(
            content=content, provider=self._provider, model=str(data.get("model") or model),
            requested_model=model, finish_reason=_normalize_finish_reason(choice.get("finish_reason")),
            usage=_extract_usage(data), latency_ms=latency_ms, request_id=req_id,
            raw_metadata={"purpose": request.purpose.value},
        )

    async def generate_structured(self, request: LLMStructuredRequest) -> LLMStructuredResponse:
        model = request.model or self._model
        cap = self._capabilities.validate_request(self._provider, model, request)
        payload = self._build_base_payload(request, model)
        if request.require_strict_schema or cap.supports_strict_json_schema:
            strict_schema = _normalize_strict_json_schema(
                request.response_schema, provider_val=self._provider.value
            )
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": request.schema_name or "structured_output", "strict": True, "schema": strict_schema},
            }
        else:
            schema_dict = _extract_schema_dict(request.response_schema)
            payload["response_format"] = {"type": "json_object"}
        data, latency_ms, req_id = await self._post_json(
            payload, timeout_s=request.timeout_seconds or self._timeout_seconds, model=model
        )
        choice = data["choices"][0]
        finish = _normalize_finish_reason(choice.get("finish_reason") if isinstance(choice, dict) else None)
        if finish == LLMFinishReason.MAX_TOKENS:
            raise LLMTruncatedResponseError(
                "Structured output truncated at max_tokens.", provider=self._provider.value,
                finish_reason="max_tokens", request_id=req_id, latency_ms=latency_ms,
            )
        raw_text = (choice.get("message") or {}).get("content") if isinstance(choice, dict) else None
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMEmptyResponseError("Structured response content is empty.", provider=self._provider.value)
        parsed = self._parser.parse(raw_text, request.response_schema, provider=self._provider.value)
        return LLMStructuredResponse(
            parsed=parsed, raw_text=raw_text, provider=self._provider, model=str(data.get("model") or model),
            requested_model=model, schema_name=request.schema_name, finish_reason=finish,
            usage=_extract_usage(data), latency_ms=latency_ms, request_id=req_id,
            raw_metadata={"purpose": request.purpose.value},
        )

    async def generate_with_tools(self, request: LLMToolRequest) -> LLMToolResponse:
        model = request.model or self._model
        self._capabilities.validate_request(self._provider, model, request)
        payload = self._build_base_payload(request, model)
        payload["tools"] = [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in request.tools
        ]
        payload["tool_choice"] = request.tool_choice
        data, latency_ms, req_id = await self._post_json(
            payload, timeout_s=request.timeout_seconds or self._timeout_seconds, model=model
        )
        choice = data["choices"][0]
        msg = choice.get("message") if isinstance(choice, dict) else {}
        tool_calls = self._normalize_tool_calls(msg.get("tool_calls") if isinstance(msg, dict) else None)
        content = msg.get("content") if isinstance(msg, dict) and isinstance(msg.get("content"), str) else ""
        if not tool_calls and not content.strip():
            raise LLMEmptyResponseError("Tool response returned neither tool calls nor text.", provider=self._provider.value)
        return LLMToolResponse(
            content=content, tool_calls=tool_calls, provider=self._provider, model=str(data.get("model") or model),
            requested_model=model, finish_reason=_normalize_finish_reason(choice.get("finish_reason") if isinstance(choice, dict) else None),
            usage=_extract_usage(data), latency_ms=latency_ms, request_id=req_id,
            raw_metadata={"purpose": request.purpose.value},
        )

    def _normalize_tool_calls(self, raw_calls: Any) -> list[LLMToolCall]:
        if raw_calls is None:
            return []
        if not isinstance(raw_calls, list):
            raise LLMResponseValidationError("Malformed tool_calls payload.", provider=self._provider.value)
        normalized: list[LLMToolCall] = []
        for idx, item in enumerate(raw_calls):
            if not isinstance(item, dict) or not isinstance(item.get("function"), dict):
                raise LLMResponseValidationError("Malformed tool call entry.", provider=self._provider.value)
            fn = item["function"]
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                parsed_args, raw_str = raw_args, json.dumps(raw_args)
            elif isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except ValueError as exc:
                    raise LLMResponseValidationError("Tool call arguments are not valid JSON.", provider=self._provider.value) from exc
                if not isinstance(parsed_args, dict):
                    raise LLMResponseValidationError("Tool call arguments must be a JSON object.", provider=self._provider.value)
                raw_str = raw_args
            else:
                raise LLMResponseValidationError("Missing tool call arguments.", provider=self._provider.value)
            normalized.append(LLMToolCall(id=str(item.get("id") or f"call_{idx}"), name=str(fn.get("name") or ""), arguments=parsed_args, raw_arguments=raw_str))
        return normalized
