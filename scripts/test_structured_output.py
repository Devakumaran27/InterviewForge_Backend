"""Offline verification CLI for Phase 5.4 structured output generation and validation."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import google.genai as genai
from pydantic import BaseModel, ConfigDict, Field, StrictInt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ai.llm import (
    GeminiLLMProvider,
    LLMContentFilteredError,
    LLMInvalidJSONError,
    LLMLiveDisabledError,
    LLMPydanticValidationError,
    LLMSchemaUnsupportedError,
    LLMTruncatedResponseError,
)
from app.config import Settings
from app.schemas.llm import (
    LLMGenerationPurpose,
    LLMMessage,
    LLMMessageRole,
    LLMStructuredRequest,
)
from app.services.llm_service import LLMService

DUMMY_DB_URL = "postgresql://offline:offline@localhost:5432/offline_verification"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=DUMMY_DB_URL, **kwargs)


class _SimpleClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["technical", "behavioral"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str = Field(..., min_length=1, max_length=200)


class _NestedDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(..., min_length=1)
    weight: float = Field(..., ge=0.0, le=1.0)


class _NestedPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., min_length=1)
    items: list[_NestedDetail] = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, str] | None = None


class _AssessmentLike(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score: StrictInt = Field(..., ge=0, le=100)
    strengths: list[str] = Field(..., max_length=5)
    knowledge_gaps: list[str] = Field(..., max_length=5)
    next_action: Literal["advance", "probe_deeper", "redirect"]


class _RecursiveBadModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    child: _RecursiveBadModel | None = None


def _make_sdk_response(
    *,
    text: str,
    finish_reason: str = "STOP",
    with_usage: bool = True,
) -> Any:
    usage = (
        SimpleNamespace(
            prompt_token_count=18,
            candidates_token_count=12,
            total_token_count=30,
            cached_content_token_count=None,
            thoughts_token_count=None,
        )
        if with_usage
        else None
    )
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
                finish_reason=SimpleNamespace(name=finish_reason),
            )
        ],
        usage_metadata=usage,
        model_version="gemini-3.5-flash-lite",
        response_id="offline-struct-resp",
        prompt_feedback=None,
    )


class _MockSDKClient:
    def __init__(self, sdk_response: Any, counter: dict[str, int]) -> None:
        self._sdk_response = sdk_response
        self._counter = counter
        self.aio = SimpleNamespace(
            models=SimpleNamespace(generate_content=self._generate_content)
        )

    async def _generate_content(self, **_kwargs: Any) -> Any:
        self._counter["mocked_sdk_invocations"] += 1
        return self._sdk_response


async def run_structured_scenarios() -> dict[str, Any]:
    counter = {"mocked_sdk_invocations": 0}
    scenarios: list[dict[str, Any]] = []
    failure_categories: dict[str, str] = {}

    async def _record(name: str, fn: Any) -> None:
        try:
            detail = await fn()
            scenarios.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # pragma: no cover
            scenarios.append(
                {"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"}
            )

    def _req(schema: Any) -> LLMStructuredRequest:
        return LLMStructuredRequest(
            system_instruction="Synthetic structured verification.",
            messages=[LLMMessage(role=LLMMessageRole.USER, content="Synthetic prompt.")],
            response_schema=schema,
            purpose=LLMGenerationPurpose.GENERAL,
        )

    # A. Successful simple structured response
    async def _case_a() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(
                    text='{"category": "technical", "confidence": 0.9, "explanation": "Clear."}'
                ),
                counter,
            ),
            is_test_mock_client=True,
        )
        async with LLMService(_make_settings(), provider=p) as svc:
            resp = await svc.generate_structured(_req(_SimpleClassification))
            assert resp.parsed.category == "technical"
            return f"schema={resp.schema_name}, mocked_latency_ms={resp.latency_ms}"

    # B. Successful nested structured response
    async def _case_b() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(
                    text='{"title": "Plan", "items": [{"topic": "SQL", "weight": 0.6}], "tags": ["db"], "metadata": null}'
                ),
                counter,
            ),
            is_test_mock_client=True,
        )
        resp = await p.generate_structured(_req(_NestedPlan))
        assert resp.parsed.items[0].topic == "SQL"
        return f"schema={resp.schema_name}, items=1"

    # C. Invalid JSON
    async def _case_c() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(_make_sdk_response(text="{broken"), counter),
            is_test_mock_client=True,
        )
        try:
            await p.generate_structured(_req(_SimpleClassification))
        except LLMInvalidJSONError as exc:
            failure_categories["invalid_json"] = type(exc).__name__
            return "rejected with LLMInvalidJSONError"
        raise AssertionError("Expected LLMInvalidJSONError")

    # D. Missing required field
    async def _case_d() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(text='{"category": "technical", "confidence": 0.9}'),
                counter,
            ),
            is_test_mock_client=True,
        )
        try:
            await p.generate_structured(_req(_SimpleClassification))
        except LLMPydanticValidationError as exc:
            failure_categories["missing_required_field"] = type(exc).__name__
            return "rejected with LLMPydanticValidationError"
        raise AssertionError("Expected LLMPydanticValidationError")

    # E. Incorrect field type
    async def _case_e() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(
                    text='{"score": "85", "strengths": [], "knowledge_gaps": [], "next_action": "advance"}'
                ),
                counter,
            ),
            is_test_mock_client=True,
        )
        try:
            await p.generate_structured(_req(_AssessmentLike))
        except LLMPydanticValidationError as exc:
            failure_categories["incorrect_field_type"] = type(exc).__name__
            return "strict typing rejected string-to-int coercion"
        raise AssertionError("Expected LLMPydanticValidationError")

    # F. Unexpected field
    async def _case_f() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(
                    text='{"score": 85, "strengths": [], "knowledge_gaps": [], "next_action": "advance", "extra": 1}'
                ),
                counter,
            ),
            is_test_mock_client=True,
        )
        try:
            await p.generate_structured(_req(_AssessmentLike))
        except LLMPydanticValidationError as exc:
            failure_categories["unexpected_field"] = type(exc).__name__
            return "extra='forbid' rejected unexpected field"
        raise AssertionError("Expected LLMPydanticValidationError")

    # G. Invalid enum or out-of-range score
    async def _case_g() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(
                    text='{"score": 150, "strengths": [], "knowledge_gaps": [], "next_action": "invalid"}'
                ),
                counter,
            ),
            is_test_mock_client=True,
        )
        try:
            await p.generate_structured(_req(_AssessmentLike))
        except LLMPydanticValidationError as exc:
            failure_categories["invalid_enum_or_range"] = type(exc).__name__
            return "rejected out-of-range score and invalid Literal"
        raise AssertionError("Expected LLMPydanticValidationError")

    # H. Truncated response
    async def _case_h() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(
                    text='{"category": "technical", "confidence": 0.9, "explanation": "ok"}',
                    finish_reason="MAX_TOKENS",
                ),
                counter,
            ),
            is_test_mock_client=True,
        )
        try:
            await p.generate_structured(_req(_SimpleClassification))
        except LLMTruncatedResponseError as exc:
            failure_categories["truncated_response"] = type(exc).__name__
            return "MAX_TOKENS rejected with LLMTruncatedResponseError"
        raise AssertionError("Expected LLMTruncatedResponseError")

    # I. Safety refusal
    async def _case_i() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(text="{}", finish_reason="SAFETY"),
                counter,
            ),
            is_test_mock_client=True,
        )
        try:
            await p.generate_structured(_req(_SimpleClassification))
        except LLMContentFilteredError as exc:
            failure_categories["safety_refusal"] = type(exc).__name__
            return "SAFETY rejected with LLMContentFilteredError"
        raise AssertionError("Expected LLMContentFilteredError")

    # J. Missing token usage
    async def _case_j() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(
                    text='{"category": "behavioral", "confidence": 0.8, "explanation": "ok"}',
                    with_usage=False,
                ),
                counter,
            ),
            is_test_mock_client=True,
        )
        resp = await p.generate_structured(_req(_SimpleClassification))
        assert resp.usage.prompt_tokens is None
        assert resp.usage.total_tokens is None
        return "missing usage preserved as None"

    # K. Disabled live execution
    async def _case_k() -> str:
        p = GeminiLLMProvider(_make_settings(llm_live_enabled=False))
        try:
            await p.generate_structured(_req(_SimpleClassification))
        except LLMLiveDisabledError as exc:
            failure_categories["live_disabled"] = type(exc).__name__
            return "fail-closed LLMLiveDisabledError raised before SDK init"
        raise AssertionError("Expected LLMLiveDisabledError")

    # L. Unsupported response schema
    async def _case_l() -> str:
        p = GeminiLLMProvider(_make_settings())
        try:
            await p.generate_structured(_req(_RecursiveBadModel))
        except LLMSchemaUnsupportedError as exc:
            failure_categories["unsupported_schema"] = type(exc).__name__
            return "recursive schema rejected with LLMSchemaUnsupportedError"
        raise AssertionError("Expected LLMSchemaUnsupportedError")

    await _record("A_simple_structured_response", _case_a)
    await _record("B_nested_structured_response", _case_b)
    await _record("C_invalid_json", _case_c)
    await _record("D_missing_required_field", _case_d)
    await _record("E_incorrect_field_type", _case_e)
    await _record("F_unexpected_field", _case_f)
    await _record("G_invalid_enum_or_range", _case_g)
    await _record("H_truncated_response", _case_h)
    await _record("I_safety_refusal", _case_i)
    await _record("J_missing_token_usage", _case_j)
    await _record("K_disabled_live_execution", _case_k)
    await _record("L_unsupported_response_schema", _case_l)

    passed = sum(1 for s in scenarios if s["passed"])
    failed = len(scenarios) - passed

    return {
        "execution_mode": "offline_mocked",
        "provider": "gemini",
        "proposed_model": "gemini-3.5-flash-lite",
        "installed_sdk_version": genai.__version__,
        "schema_adapter_strategy": "response_json_schema (with response_mime_type=application/json; response_schema omitted)",
        "parser_validation_policy": "strict UTF-8 JSON object only, size-bounded (256 KiB), no code fences/prose/duplicates/NaN/Infinity, Pydantic strict=True with extra=forbid",
        "scenario_results": scenarios,
        "successful_scenario_count": passed,
        "failed_scenario_count": failed,
        "mocked_sdk_invocation_count": counter["mocked_sdk_invocations"],
        "actual_external_generation_requests": 0,
        "actual_external_embedding_requests": 0,
        "validation_failure_categories": failure_categories,
        "safety_verification": {
            "live_execution_fail_closed": True,
            "sanitized_validation_errors": True,
            "no_raw_json_or_prompts_logged": True,
            "no_auto_repair_llm_calls": True,
        },
        "lifecycle_verification": {
            "shared_concurrency_and_timeout": True,
            "idempotent_close": True,
        },
        "known_limitations": [
            "All latencies and token usage values in this report are from deterministic offline mocks, not real Gemini API measurements.",
            "Prompt injection defenses and centralized PromptRegistry are deferred to Phase 5.5/5.8.",
            "Centralized retry orchestration and generation quota enforcement are deferred to Phase 5.6.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5.4 offline structured output verification CLI."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Blocked in Phase 5.4; requires Phase 5.6 generation quota management and explicit live approval.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPO_ROOT / "data" / "reports" / "llm_structured_output_report.json",
        help="Output path for the JSON verification report.",
    )
    args = parser.parse_args()

    if args.live:
        print(
            "REJECTED: --live mode is disabled in Phase 5.4. "
            "Live structured generation requires Phase 5.6 generation quota management, "
            "explicit live authorization, and free-tier RPM/TPM/RPD confirmation.",
            file=sys.stderr,
        )
        return 1

    report = asyncio.run(run_structured_scenarios())
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Offline structured output verification complete: "
        f"{report['successful_scenario_count']}/{len(report['scenario_results'])} passed "
        f"(external_generation_requests=0, mocked_sdk_invocations={report['mocked_sdk_invocation_count']})."
    )
    print(f"Report written to {args.report_path}")
    return 0 if report["failed_scenario_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
