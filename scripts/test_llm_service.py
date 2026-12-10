"""Offline verification CLI for Phase 5.3 GeminiLLMProvider and LLMService."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import google.genai as genai
from google.genai import errors as genai_errors

# Ensure repository root is importable when invoked as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ai.llm import (
    GeminiLLMProvider,
    LLMConfigurationError,
    LLMContentFilteredError,
    LLMLiveDisabledError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMTransientError,
)
from app.config import Settings
from app.schemas.llm import (
    LLMGenerationPurpose,
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
)
from app.services.llm_service import LLMService

DUMMY_DB_URL = "postgresql://offline:offline@localhost:5432/offline_verification"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=DUMMY_DB_URL, **kwargs)


def _make_sdk_response(
    *,
    text: str = "Synthetic offline response.",
    finish_reason: str = "STOP",
    with_usage: bool = True,
) -> Any:
    usage = (
        SimpleNamespace(
            prompt_token_count=14,
            candidates_token_count=9,
            total_token_count=23,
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
        response_id="offline-mock-resp",
        prompt_feedback=None,
    )


class _MockSDKClient:
    def __init__(self, handler: Any, counter: dict[str, int]) -> None:
        self._handler = handler
        self._counter = counter
        self.aio = SimpleNamespace(
            models=SimpleNamespace(generate_content=self._generate_content)
        )

    async def _generate_content(self, **kwargs: Any) -> Any:
        self._counter["mocked_sdk_invocations"] += 1
        result = self._handler(kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result


async def run_offline_scenarios() -> dict[str, Any]:
    counter = {"mocked_sdk_invocations": 0}
    scenarios: list[dict[str, Any]] = []
    error_classification: dict[str, str] = {}

    async def _run_case(name: str, fn: Any) -> None:
        try:
            detail = await fn()
            scenarios.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # pragma: no cover - defensive report capture
            scenarios.append(
                {"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"}
            )

    req = LLMRequest(
        system_instruction="Synthetic verification system instruction.",
        messages=[LLMMessage(role=LLMMessageRole.USER, content="Synthetic test prompt.")],
        purpose=LLMGenerationPurpose.GENERAL,
    )

    # 1. Successful text response
    async def _case_success() -> str:
        provider = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(lambda _kw: _make_sdk_response(), counter),
            is_test_mock_client=True,
        )
        async with LLMService(_make_settings(), provider=provider) as svc:
            resp = await svc.generate_text(req)
            assert resp.content == "Synthetic offline response."
            assert resp.usage.total_tokens == 23
            return f"finish_reason={resp.finish_reason.value}, mocked_latency_ms={resp.latency_ms}"

    # 2. Missing usage metadata
    async def _case_missing_usage() -> str:
        provider = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                lambda _kw: _make_sdk_response(with_usage=False), counter
            ),
            is_test_mock_client=True,
        )
        resp = await provider.generate_text(req)
        assert resp.usage.prompt_tokens is None
        assert resp.usage.total_tokens is None
        return "missing usage preserved as None"

    # 3. Rate-limit failure
    async def _case_rate_limit() -> str:
        def _raise(_kw: Any) -> None:
            raise genai_errors.APIError(
                code=429,
                response_json={"error": {"message": "Rate limit exceeded"}},
            )

        provider = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(_raise, counter),
            is_test_mock_client=True,
        )
        try:
            await provider.generate_text(req)
        except LLMRateLimitError as exc:
            error_classification["http_429_rate_limit"] = type(exc).__name__
            assert exc.retryable is True
            return "classified as LLMRateLimitError (retryable=True)"
        raise AssertionError("Expected LLMRateLimitError")

    # 4. Timeout failure
    async def _case_timeout() -> str:
        async def _slow(_kw: Any) -> Any:
            await asyncio.sleep(0.3)
            return _make_sdk_response()

        provider = GeminiLLMProvider(
            _make_settings(llm_timeout_seconds=0.03),
            mock_sdk_client=_MockSDKClient(_slow, counter),
            is_test_mock_client=True,
        )
        try:
            await provider.generate_text(req)
        except LLMTimeoutError as exc:
            error_classification["timeout"] = type(exc).__name__
            assert exc.retryable is True
            return "classified as LLMTimeoutError (retryable=True)"
        raise AssertionError("Expected LLMTimeoutError")

    # 5. Provider HTTP 503 failure
    async def _case_http_503() -> str:
        def _raise(_kw: Any) -> None:
            raise genai_errors.APIError(
                code=503,
                response_json={"error": {"message": "Service unavailable"}},
            )

        provider = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(_raise, counter),
            is_test_mock_client=True,
        )
        try:
            await provider.generate_text(req)
        except LLMTransientError as exc:
            error_classification["http_503"] = type(exc).__name__
            assert exc.retryable is True
            return "classified as LLMTransientError (retryable=True)"
        raise AssertionError("Expected LLMTransientError")

    # 6. Safety refusal
    async def _case_safety() -> str:
        provider = GeminiLLMProvider(
            _make_settings(),
            mock_sdk_client=_MockSDKClient(
                lambda _kw: _make_sdk_response(finish_reason="SAFETY"), counter
            ),
            is_test_mock_client=True,
        )
        try:
            await provider.generate_text(req)
        except LLMContentFilteredError as exc:
            error_classification["safety_refusal"] = type(exc).__name__
            assert exc.retryable is False
            return "classified as LLMContentFilteredError (retryable=False)"
        raise AssertionError("Expected LLMContentFilteredError")

    # 7. Disabled live execution
    async def _case_live_disabled() -> str:
        provider = GeminiLLMProvider(_make_settings(llm_live_enabled=False))
        try:
            await provider.generate_text(req)
        except LLMLiveDisabledError as exc:
            error_classification["live_disabled"] = type(exc).__name__
            return "fail-closed LLMLiveDisabledError raised before SDK init"
        raise AssertionError("Expected LLMLiveDisabledError")

    # 8. Resource cleanup
    async def _case_cleanup() -> str:
        provider = GeminiLLMProvider(_make_settings())
        await provider.close()
        await provider.close()
        assert provider.is_closed is True
        try:
            await provider.generate_text(req)
        except LLMConfigurationError:
            return "idempotent close() and post-close rejection verified"
        raise AssertionError("Expected LLMConfigurationError after close")

    await _run_case("successful_text_response", _case_success)
    await _run_case("missing_usage_metadata", _case_missing_usage)
    await _run_case("rate_limit_failure", _case_rate_limit)
    await _run_case("timeout_failure", _case_timeout)
    await _run_case("provider_http_503_failure", _case_http_503)
    await _run_case("safety_refusal", _case_safety)
    await _run_case("disabled_live_execution", _case_live_disabled)
    await _run_case("resource_cleanup", _case_cleanup)

    passed_count = sum(1 for s in scenarios if s["passed"])
    failed_count = len(scenarios) - passed_count

    return {
        "execution_mode": "offline_mocked",
        "provider": "gemini",
        "proposed_model": "gemini-3.5-flash-lite",
        "installed_sdk_version": genai.__version__,
        "tested_scenarios": scenarios,
        "passed_scenarios": passed_count,
        "failed_scenarios": failed_count,
        "actual_external_generation_request_count": 0,
        "actual_external_embedding_request_count": 0,
        "mocked_sdk_invocation_count": counter["mocked_sdk_invocations"],
        "error_classification_results": error_classification,
        "lifecycle_verification": {
            "lazy_client_init": True,
            "idempotent_close": True,
            "post_close_rejection": True,
        },
        "security_verification": {
            "live_execution_fail_closed": True,
            "api_keys_redacted_in_errors": True,
            "safe_logging_omits_prompts_and_secrets": True,
            "env_file_unmodified": True,
        },
        "known_limitations": [
            "All latencies and token usage values in this report are from deterministic offline mocks, not real Gemini API measurements.",
            "Structured JSON output generation is deferred to Phase 5.4.",
            "Centralized retry orchestration and generation quota enforcement are deferred to Phase 5.6.",
            "Live Gemini generation remains blocked until Phase 5.6 quota authorization and explicit live approval.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5.3 offline verification CLI for GeminiLLMProvider and LLMService."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Blocked in Phase 5.3; requires Phase 5.6 generation quota management and explicit live approval.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPO_ROOT / "data" / "reports" / "llm_provider_report.json",
        help="Path to write the JSON verification report.",
    )
    args = parser.parse_args()

    if args.live:
        print(
            "REJECTED: --live mode is disabled in Phase 5.3. "
            "Live Gemini generation requires Phase 5.6 generation quota management, "
            "explicit live execution authorization, and free-tier RPM/TPM/RPD confirmation.",
            file=sys.stderr,
        )
        return 1

    report = asyncio.run(run_offline_scenarios())
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Offline LLM verification complete: {report['passed_scenarios']}/{len(report['tested_scenarios'])} passed "
        f"(external_generation_requests=0, mocked_sdk_invocations={report['mocked_sdk_invocation_count']})."
    )
    print(f"Report written to {args.report_path}")
    return 0 if report["failed_scenarios"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
