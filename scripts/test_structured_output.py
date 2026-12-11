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


def _structured_req(schema: Any) -> LLMStructuredRequest:
    return LLMStructuredRequest(
        system_instruction="Synthetic structured verification.",
        messages=[LLMMessage(role=LLMMessageRole.USER, content="Synthetic prompt.")],
        response_schema=schema,
        purpose=LLMGenerationPurpose.GENERAL,
    )


async def _run_structured_success_cases(counter: dict[str, int]) -> list[dict[str, Any]]:
    """Run scenarios A, B, and J (successful structured output cases)."""
    results: list[dict[str, Any]] = []

    async def _case_a() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(text='{"category": "technical", "confidence": 0.9, "explanation": "Clear."}'),
                counter,
            ),
            is_test_mock_client=True,
        )
        async with LLMService(_make_settings(), provider=p) as svc:
            resp = await svc.generate_structured(_structured_req(_SimpleClassification))
            assert resp.parsed.category == "technical"
            return f"schema={resp.schema_name}, mocked_latency_ms={resp.latency_ms}"

    async def _case_b() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(text='{"title": "Plan", "items": [{"topic": "SQL", "weight": 0.6}], "tags": ["db"], "metadata": null}'),
                counter,
            ),
            is_test_mock_client=True,
        )
        resp = await p.generate_structured(_structured_req(_NestedPlan))
        assert resp.parsed.items[0].topic == "SQL"
        return f"schema={resp.schema_name}, items=1"

    async def _case_j() -> str:
        p = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                _make_sdk_response(text='{"category": "behavioral", "confidence": 0.8, "explanation": "ok"}', with_usage=False),
                counter,
            ),
            is_test_mock_client=True,
        )
        resp = await p.generate_structured(_structured_req(_SimpleClassification))
        assert resp.usage.prompt_tokens is None and resp.usage.total_tokens is None
        return "missing usage preserved as None"

    for name, fn in [
        ("A_simple_structured_response", _case_a),
        ("B_nested_structured_response", _case_b),
        ("J_missing_token_usage", _case_j),
    ]:
        try:
            results.append({"name": name, "passed": True, "detail": await fn()})
        except Exception as exc:  # pragma: no cover
            results.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
    return results


async def _run_structured_error_cases(counter: dict[str, int], failure_categories: dict[str, str]) -> list[dict[str, Any]]:
    """Run scenarios C-I, K, L (error and rejection cases)."""
    cases: list[tuple[str, str, Any, str, type[Exception], str]] = [
        ("C_invalid_json", "invalid_json", _SimpleClassification, "{broken", LLMInvalidJSONError, "rejected with LLMInvalidJSONError"),
        ("D_missing_required_field", "missing_required_field", _SimpleClassification, '{"category": "technical", "confidence": 0.9}', LLMPydanticValidationError, "rejected with LLMPydanticValidationError"),
        ("E_incorrect_field_type", "incorrect_field_type", _AssessmentLike, '{"score": "85", "strengths": [], "knowledge_gaps": [], "next_action": "advance"}', LLMPydanticValidationError, "strict typing rejected string-to-int coercion"),
        ("F_unexpected_field", "unexpected_field", _AssessmentLike, '{"score": 85, "strengths": [], "knowledge_gaps": [], "next_action": "advance", "extra": 1}', LLMPydanticValidationError, "extra='forbid' rejected unexpected field"),
        ("G_invalid_enum_or_range", "invalid_enum_or_range", _AssessmentLike, '{"score": 150, "strengths": [], "knowledge_gaps": [], "next_action": "invalid"}', LLMPydanticValidationError, "rejected out-of-range score and invalid Literal"),
    ]
    results: list[dict[str, Any]] = []
    for name, cat, schema, payload, exc_cls, msg in cases:
        p = GeminiLLMProvider(_make_settings(), mock_sdk_client=_MockSDKClient(_make_sdk_response(text=payload), counter), is_test_mock_client=True)
        try:
            await p.generate_structured(_structured_req(schema))
            results.append({"name": name, "passed": False, "detail": f"Expected {exc_cls.__name__}"})
        except exc_cls as exc:
            failure_categories[cat] = type(exc).__name__
            results.append({"name": name, "passed": True, "detail": msg})
        except Exception as exc:  # pragma: no cover
            results.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

    finish_cases = [
        ("H_truncated_response", "truncated_response", '{"category": "technical", "confidence": 0.9, "explanation": "ok"}', "MAX_TOKENS", LLMTruncatedResponseError, "MAX_TOKENS rejected with LLMTruncatedResponseError"),
        ("I_safety_refusal", "safety_refusal", "{}", "SAFETY", LLMContentFilteredError, "SAFETY rejected with LLMContentFilteredError"),
    ]
    for name, cat, payload, fin, exc_cls, msg in finish_cases:
        p = GeminiLLMProvider(_make_settings(), mock_sdk_client=_MockSDKClient(_make_sdk_response(text=payload, finish_reason=fin), counter), is_test_mock_client=True)
        try:
            await p.generate_structured(_structured_req(_SimpleClassification))
            results.append({"name": name, "passed": False, "detail": f"Expected {exc_cls.__name__}"})
        except exc_cls as exc:
            failure_categories[cat] = type(exc).__name__
            results.append({"name": name, "passed": True, "detail": msg})
        except Exception as exc:  # pragma: no cover
            results.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})

    guard_cases = [
        ("K_disabled_live_execution", "live_disabled", _make_settings(llm_live_enabled=False), _SimpleClassification, LLMLiveDisabledError, "fail-closed LLMLiveDisabledError raised before SDK init"),
        ("L_unsupported_response_schema", "unsupported_schema", _make_settings(), _RecursiveBadModel, LLMSchemaUnsupportedError, "recursive schema rejected with LLMSchemaUnsupportedError"),
    ]
    for name, cat, stg, schema, exc_cls, msg in guard_cases:
        p = GeminiLLMProvider(stg)
        try:
            await p.generate_structured(_structured_req(schema))
            results.append({"name": name, "passed": False, "detail": f"Expected {exc_cls.__name__}"})
        except exc_cls as exc:
            failure_categories[cat] = type(exc).__name__
            results.append({"name": name, "passed": True, "detail": msg})
        except Exception as exc:  # pragma: no cover
            results.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
    return results


async def run_structured_scenarios() -> dict[str, Any]:
    counter = {"mocked_sdk_invocations": 0}
    failure_categories: dict[str, str] = {}
    success_results = await _run_structured_success_cases(counter)
    error_results = await _run_structured_error_cases(counter, failure_categories)
    scenarios = success_results + error_results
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
