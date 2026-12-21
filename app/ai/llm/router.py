"""Task-based MultiLLMRouter with bounded retry, ordered fallback, and shared budget."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import time
from typing import Any, TypeVar

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.capabilities import ProviderCapabilityRegistry
from app.ai.llm.circuit_breaker import CircuitBreakerRegistry, ProviderCircuitBreaker
from app.ai.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMDailyQuotaExhaustedError,
    LLMLiveDisabledError,
    LLMModelNotFoundError,
    LLMPermissionError,
    LLMQuotaWaitExceededError,
    LLMRequestBudgetExhaustedError,
    LLMResponseValidationError,
    LLMSchemaUnsupportedError,
    LLMServiceError,
    LLMTimeoutError,
)
from app.ai.llm.quota_manager import GenerationQuotaManager
from app.ai.llm.retry_manager import (
    RequestBudgetController,
    RetryManager,
    extract_retry_after_from_exception,
)
from app.schemas.llm import LLMProviderName, LLMRequest, LLMTaskType, LLMUsage
from app.schemas.llm_quota import RetryConfiguration

logger = logging.getLogger(__name__)
T = TypeVar("T")

TASK_PROVIDER_ORDER: dict[LLMTaskType, tuple[LLMProviderName, ...]] = {
    LLMTaskType.GENERAL: (LLMProviderName.GEMINI, LLMProviderName.GROQ, LLMProviderName.NVIDIA),
    LLMTaskType.TOOL_CALLING: (LLMProviderName.GROQ, LLMProviderName.GEMINI, LLMProviderName.NVIDIA),
    LLMTaskType.MCP_REASONING: (LLMProviderName.NVIDIA, LLMProviderName.GEMINI, LLMProviderName.GROQ),
}

_FALLBACK_ELIGIBLE_ERRORS = (
    LLMTimeoutError,
    LLMDailyQuotaExhaustedError,
    LLMQuotaWaitExceededError,
    LLMAuthenticationError,
    LLMPermissionError,
    LLMModelNotFoundError,
    LLMSchemaUnsupportedError,
    LLMResponseValidationError,
    LLMLiveDisabledError,
)


@dataclass(frozen=True, slots=True)
class RoutingPolicyConfig:
    """Conservative free-tier defaults for centralized routing and retry."""

    max_attempts_per_provider: int = 2
    max_total_attempts: int = 4
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 10.0
    total_deadline_seconds: float = 60.0


@dataclass(frozen=True, slots=True)
class RoutedExecutionResult:
    """Result and sanitized routing telemetry from MultiLLMRouter."""

    response: Any
    provider: LLMProviderName
    model: str
    attempts_used: int
    retries_performed: int
    fallback_count: int
    fallback_reason: str | None = None


class MultiLLMRouter:
    """Centralized task-based router enforcing shared budget, breakers, and single retry layer."""

    def __init__(
        self,
        *,
        providers: dict[LLMProviderName, BaseLLMProvider],
        budget_controller: RequestBudgetController,
        capability_registry: ProviderCapabilityRegistry | None = None,
        circuit_breakers: CircuitBreakerRegistry | None = None,
        retry_manager: RetryManager | None = None,
        quota_managers: dict[LLMProviderName, GenerationQuotaManager] | None = None,
        policy: RoutingPolicyConfig | None = None,
        provider_enabled_fn: Callable[[LLMProviderName], bool] | None = None,
        is_external_fn: Callable[[BaseLLMProvider], bool] | None = None,
    ) -> None:
        self._providers = dict(providers)
        self._budget = budget_controller
        self._capabilities = capability_registry or ProviderCapabilityRegistry()
        self._breakers = circuit_breakers or CircuitBreakerRegistry()
        self._policy = policy or RoutingPolicyConfig()
        self._retry = retry_manager or RetryManager(
            RetryConfiguration(
                max_retries=max(0, self._policy.max_attempts_per_provider - 1),
                initial_delay_seconds=self._policy.initial_backoff_seconds,
                max_delay_seconds=self._policy.max_backoff_seconds,
                total_execution_timeout_seconds=self._policy.total_deadline_seconds,
            )
        )
        self._quota_managers = dict(quota_managers or {})
        self._provider_enabled_fn = provider_enabled_fn
        self._is_external_fn = is_external_fn

    def ordered_providers_for_task(self, task_type: LLMTaskType) -> tuple[LLMProviderName, ...]:
        """Return deterministic provider order for the given trusted task classification."""
        base = TASK_PROVIDER_ORDER[task_type]
        if LLMProviderName.MOCK in self._providers and LLMProviderName.MOCK not in base:
            return (*base, LLMProviderName.MOCK)
        return base

    async def execute(
        self,
        *,
        request_id: str,
        request: LLMRequest,
        estimated_tokens: int,
        attempt_timeout_seconds: float,
        operation_fn: Callable[[BaseLLMProvider, float], Awaitable[tuple[T, LLMUsage | None]]],
    ) -> RoutedExecutionResult:
        """Route request across eligible providers with bounded retries and ordered fallback."""
        deadline = self._retry._monotonic() + self._policy.total_deadline_seconds
        candidates, prefilter_err = self._filter_candidates(request)
        if not candidates:
            raise prefilter_err or LLMConfigurationError("No eligible LLM provider available for task.")

        total_attempts = 0
        fallback_count = 0
        last_fallback_reason: str | None = None
        last_error: LLMServiceError | None = None

        for idx, (pname, provider, model) in enumerate(candidates):
            breaker = self._breakers.get(pname, model)
            allowed, is_probe = await breaker.try_acquire_slot()
            if not allowed:
                last_fallback_reason = "circuit_open"
                continue
            if idx > 0 and last_fallback_reason is not None:
                fallback_count += 1
            res, err, used, reason = await self._run_provider_attempts(
                request_id=request_id, task_type=request.task_type, pname=pname,
                provider=provider, model=model, breaker=breaker, is_probe=is_probe,
                estimated_tokens=estimated_tokens, attempt_timeout_seconds=attempt_timeout_seconds,
                deadline=deadline, total_attempts=total_attempts, operation_fn=operation_fn,
            )
            total_attempts += used
            if res is not None:
                return RoutedExecutionResult(
                    response=res, provider=pname, model=model, attempts_used=total_attempts,
                    retries_performed=max(0, total_attempts - 1 - fallback_count),
                    fallback_count=fallback_count, fallback_reason=last_fallback_reason,
                )
            last_error = err
            last_fallback_reason = reason
            if err is not None and not self._can_fallback(err):
                raise err

        raise last_error or LLMServiceError("All eligible LLM providers failed.")

    def _filter_candidates(
        self, request: LLMRequest
    ) -> tuple[list[tuple[LLMProviderName, BaseLLMProvider, str]], LLMServiceError | None]:
        eligible: list[tuple[LLMProviderName, BaseLLMProvider, str]] = []
        last_err: LLMServiceError | None = None
        for pname in self.ordered_providers_for_task(request.task_type):
            provider = self._providers.get(pname)
            if provider is None:
                continue
            if self._provider_enabled_fn is not None and not self._provider_enabled_fn(pname):
                continue
            model = request.model or provider.model_name
            try:
                self._capabilities.validate_request(pname, model, request)
            except LLMServiceError as exc:
                last_err = exc
                continue
            eligible.append((pname, provider, model))
        return eligible, last_err

    async def _run_provider_attempts(
        self,
        *,
        request_id: str,
        task_type: LLMTaskType,
        pname: LLMProviderName,
        provider: BaseLLMProvider,
        model: str,
        breaker: ProviderCircuitBreaker,
        is_probe: bool,
        estimated_tokens: int,
        attempt_timeout_seconds: float,
        deadline: float,
        total_attempts: int,
        operation_fn: Callable[[BaseLLMProvider, float], Awaitable[tuple[T, LLMUsage | None]]],
    ) -> tuple[T | None, LLMServiceError | None, int, str | None]:
        used = 0
        qm = self._quota_managers.get(pname)
        is_ext = self._is_external_fn(provider) if self._is_external_fn else (pname != LLMProviderName.MOCK)
        probe_active = is_probe

        for attempt_idx in range(1, self._policy.max_attempts_per_provider + 1):
            if total_attempts + used >= self._policy.max_total_attempts:
                await breaker.release_probe(is_probe=probe_active)
                return None, LLMRequestBudgetExhaustedError("Logical request attempt limit reached."), used, "attempt_limit"
            try:
                used += 1
                res, _usage, _wait = await self._retry._run_attempt(
                    attempt_idx=attempt_idx, request_id=request_id, estimated_tokens=estimated_tokens,
                    attempt_timeout_seconds=attempt_timeout_seconds, deadline=deadline,
                    operation=lambda eff_t: operation_fn(provider, eff_t),
                    quota_manager=qm, budget_controller=self._budget, is_external=is_ext,
                )
                await breaker.record_success(is_probe=probe_active)
                return res, None, used, None
            except asyncio.CancelledError:
                await breaker.release_probe(is_probe=probe_active)
                raise
            except LLMRequestBudgetExhaustedError:
                await breaker.release_probe(is_probe=probe_active)
                raise
            except LLMServiceError as exc:
                should_retry, err_res = await self._handle_attempt_error(
                    exc=exc, request_id=request_id, task_type=task_type, pname=pname, model=model,
                    breaker=breaker, is_probe=probe_active, attempt_idx=attempt_idx,
                    total_used=total_attempts + used, deadline=deadline,
                )
                probe_active = False
                if should_retry:
                    continue
                return None, err_res, used, type(err_res).__name__
        return None, None, used, "retries_exhausted"

    async def _handle_attempt_error(
        self,
        *,
        exc: LLMServiceError,
        request_id: str,
        task_type: LLMTaskType,
        pname: LLMProviderName,
        model: str,
        breaker: ProviderCircuitBreaker,
        is_probe: bool,
        attempt_idx: int,
        total_used: int,
        deadline: float,
    ) -> tuple[bool, LLMServiceError]:
        retry_after = extract_retry_after_from_exception(exc)
        if self._retry.is_retryable_exception(exc):
            await breaker.record_transient_failure(is_probe=is_probe, retry_after_seconds=retry_after)
            if attempt_idx < self._policy.max_attempts_per_provider and total_used < self._policy.max_total_attempts:
                try:
                    delay = self._retry._compute_retry_delay(attempt_idx, retry_after, deadline)
                    await self._retry._sleep(delay)
                    return True, exc
                except LLMQuotaWaitExceededError as wait_exc:
                    return False, wait_exc
        else:
            await breaker.release_probe(is_probe=is_probe)
        logger.info(
            "Provider attempt failed",
            extra={"request_id": request_id, "task_type": task_type.value, "provider": pname.value, "model": model, "attempt": attempt_idx, "error_category": type(exc).__name__},
        )
        return False, exc

    @staticmethod
    def _can_fallback(exc: LLMServiceError) -> bool:
        if isinstance(exc, LLMRequestBudgetExhaustedError):
            return False
        if isinstance(exc, _FALLBACK_ELIGIBLE_ERRORS):
            return True
        return bool(exc.retryable)
