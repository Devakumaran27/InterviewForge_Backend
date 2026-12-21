"""Provider-independent asynchronous LLM orchestration service."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from types import TracebackType
from typing import Any, AsyncIterator

from pydantic import BaseModel

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.exceptions import (
    LLMConfigurationError,
    LLMSchemaUnsupportedError,
    LLMServiceError,
    LLMTimeoutError,
)
from app.ai.llm.execution_guard import LiveExecutionGuard
from app.ai.llm.factory import LLMProviderFactory
from app.ai.llm.quota_manager import GenerationQuotaManager
from app.ai.llm.retry_manager import RequestBudgetController, RetryManager
from app.ai.llm.router import MultiLLMRouter, RoutedExecutionResult
from app.ai.llm.token_budget import TokenBudgetManager
from app.ai.prompts.integration import (
    rendered_prompt_to_llm_request,
    rendered_prompt_to_structured_request,
)
from app.config import Settings, get_settings
from app.schemas.llm import (
    LLMRequest,
    LLMResponse,
    LLMStructuredRequest,
    LLMStructuredResponse,
    LLMToolRequest,
    LLMToolResponse,
    LLMUsage,
)
from app.schemas.llm_quota import (
    GenerationExecutionMetrics,
    GenerationQuotaConfiguration,
    GenerationRequestBudget,
    RetryConfiguration,
)
from app.schemas.prompt import RenderedPrompt

logger = logging.getLogger(__name__)


class LLMService:
    """Provider-independent async LLM service with quota, budget, retry, and lifecycle."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        provider: BaseLLMProvider | None = None,
        factory: LLMProviderFactory | None = None,
        token_budget_manager: TokenBudgetManager | None = None,
        quota_config: GenerationQuotaConfiguration | None = None,
        quota_manager: GenerationQuotaManager | None = None,
        retry_manager: RetryManager | None = None,
        request_budget: GenerationRequestBudget | None = None,
        budget_controller: RequestBudgetController | None = None,
        execution_guard: LiveExecutionGuard | None = None,
        router: MultiLLMRouter | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._provider = provider
        self._owns_provider = provider is None
        self._factory = factory or LLMProviderFactory()
        self._semaphore = asyncio.Semaphore(self._settings.llm_max_concurrency)
        self._closed = False

        self._token_budget_manager = token_budget_manager or TokenBudgetManager(
            max_input_tokens=self._settings.llm_max_input_tokens,
            max_output_tokens=self._settings.llm_max_output_tokens,
            estimation_margin=self._settings.llm_token_estimation_margin,
        )
        self._quota_config = quota_config or GenerationQuotaConfiguration(
            provider=self._settings.llm_provider,
            model=self._settings.llm_model,
            quota_bucket_id=f"{self._settings.llm_provider}:default:{self._settings.llm_model}",
            rpm_limit=self._settings.llm_generation_rpm_limit,
            tpm_limit=self._settings.llm_generation_tpm_limit,
            rpd_limit=self._settings.llm_generation_rpd_limit,
            tpd_limit=self._settings.llm_generation_tpd_limit,
            safety_margin=self._settings.llm_quota_safety_margin,
            max_wait_seconds=self._settings.llm_max_quota_wait_seconds,
            quota_verified=self._settings.llm_generation_quota_verified,
        )
        self._quota_manager = quota_manager
        self._owns_quota_manager = False
        self._retry_manager = retry_manager or RetryManager(
            RetryConfiguration(
                max_retries=self._settings.llm_max_retries,
                initial_delay_seconds=self._settings.llm_initial_retry_delay,
                max_delay_seconds=self._settings.llm_max_retry_delay,
                total_execution_timeout_seconds=self._settings.llm_total_execution_timeout_seconds,
            )
        )
        self._request_budget = request_budget or GenerationRequestBudget(
            scope_id="default-offline-scope",
            max_requests=0,
        )
        self._budget_controller = budget_controller or RequestBudgetController(self._request_budget)
        self._execution_guard = execution_guard or LiveExecutionGuard()
        self._router = router

        # Request-scoped telemetry avoids cross-request leakage under concurrency.
        self._metrics_by_request: dict[str, GenerationExecutionMetrics] = {}
        self.last_execution_metadata: dict[str, Any] | None = None

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def request_budget(self) -> GenerationRequestBudget:
        return self._request_budget

    def get_execution_metrics(
        self, request_id: str
    ) -> GenerationExecutionMetrics | None:
        return self._metrics_by_request.get(request_id)

    def _ensure_not_closed(self) -> None:
        if self._closed:
            raise LLMConfigurationError("LLMService has been closed.")

    def _get_provider(self) -> BaseLLMProvider:
        self._ensure_not_closed()
        if self._provider is None:
            self._provider = self._factory.create_provider(self._settings)
        return self._provider

    @asynccontextmanager
    async def _maybe_acquire_semaphore(
        self, provider: BaseLLMProvider
    ) -> AsyncIterator[None]:
        if getattr(provider, "manages_own_concurrency", False):
            yield
            return
        async with self._semaphore:
            yield

    async def _execute_with_timeout(
        self,
        provider: BaseLLMProvider,
        coro: Any,
        timeout_seconds: float,
    ) -> Any:
        if getattr(provider, "manages_own_timeout", False):
            return await coro
        try:
            return await asyncio.wait_for(coro, timeout=timeout_seconds)
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"LLM request timed out after {timeout_seconds:.1f}s.",
                provider=provider.provider_name.value,
            ) from exc

    def _record_failure_metrics(
        self,
        *,
        correlation_id: str,
        provider: BaseLLMProvider,
        validated_request: LLMRequest | LLMStructuredRequest,
        execution_mode: str,
        schema_label: str | None,
        is_structured: bool,
        budget: Any,
        start: float,
        exc: Exception,
    ) -> None:
        self._record_metrics(
            GenerationExecutionMetrics(
                request_id=correlation_id,
                provider=provider.provider_name.value,
                model=validated_request.model or provider.model_name,
                purpose=validated_request.purpose.value,
                execution_mode=execution_mode,
                schema_name=schema_label,
                validation_success=False if is_structured else None,
                estimated_input_tokens=budget.estimated_input_tokens,
                reserved_tokens=budget.reserved_tokens,
                total_execution_latency_ms=round((time.monotonic() - start) * 1000.0, 3),
                request_budget_consumed=self._request_budget.consumed_external_requests,
                finish_reason="error",
                error_category=type(exc).__name__,
                final_status="failed",
            )
        )

    def _record_success_metrics(
        self,
        *,
        correlation_id: str,
        response: Any,
        validated_request: LLMRequest | LLMStructuredRequest,
        execution_mode: str,
        schema_label: str | None,
        is_structured: bool,
        budget: Any,
        retry_result: Any,
        start: float,
    ) -> None:
        self._record_metrics(
            GenerationExecutionMetrics(
                request_id=response.request_id or correlation_id,
                provider=response.provider.value,
                model=response.model,
                purpose=validated_request.purpose.value,
                execution_mode=execution_mode,
                schema_name=(getattr(response, "schema_name", None) or schema_label if is_structured else None),
                validation_success=True if is_structured else None,
                estimated_input_tokens=budget.estimated_input_tokens,
                reserved_tokens=budget.reserved_tokens,
                actual_input_tokens=response.usage.prompt_tokens,
                actual_output_tokens=response.usage.completion_tokens,
                actual_total_tokens=response.usage.total_tokens,
                cached_input_tokens=response.usage.cached_input_tokens,
                reasoning_tokens=response.usage.reasoning_tokens,
                quota_wait_seconds=retry_result.total_wait_seconds,
                provider_latency_ms=response.latency_ms,
                total_execution_latency_ms=round((time.monotonic() - start) * 1000.0, 3),
                retry_count=retry_result.retries_performed,
                request_budget_consumed=self._request_budget.consumed_external_requests,
                finish_reason=response.finish_reason.value,
                error_category=None,
                final_status="completed",
            )
        )

    async def _execute_routed(
        self,
        *,
        validated_request: LLMRequest | LLMStructuredRequest | LLMToolRequest,
        mode: str,
        schema_label: str | None = None,
    ) -> Any:
        assert self._router is not None
        correlation_id = f"llm-{uuid.uuid4().hex[:12]}"
        start = time.monotonic()
        budget = self._token_budget_manager.estimate_budget(
            validated_request, default_max_output_tokens=self._settings.llm_max_output_tokens
        )
        attempt_timeout = validated_request.timeout_seconds or self._settings.llm_timeout_seconds

        async def _op(prov: BaseLLMProvider, eff_timeout: float) -> tuple[Any, LLMUsage | None]:
            req_eff = (
                validated_request.model_copy(update={"timeout_seconds": eff_timeout})
                if getattr(prov, "manages_own_timeout", False)
                else validated_request
            )
            async with self._maybe_acquire_semaphore(prov):
                if mode == "tools":
                    coro = prov.generate_with_tools(req_eff)  # type: ignore[arg-type]
                elif mode == "structured":
                    coro = prov.generate_structured(req_eff)  # type: ignore[arg-type]
                else:
                    coro = prov.generate_text(req_eff)
                resp = await self._execute_with_timeout(prov, coro, eff_timeout)
                return resp, resp.usage

        routed: RoutedExecutionResult = await self._router.execute(
            request_id=correlation_id, request=validated_request,
            estimated_tokens=budget.reserved_tokens, attempt_timeout_seconds=attempt_timeout,
            operation_fn=_op,
        )
        resp = routed.response
        self._record_success_metrics(
            correlation_id=correlation_id, response=resp, validated_request=validated_request,
            execution_mode="live" if self._settings.llm_live_enabled else "offline_mocked",
            schema_label=schema_label, is_structured=(mode == "structured"),
            budget=budget, retry_result=type("_R", (), {"total_wait_seconds": 0.0, "retries_performed": routed.retries_performed})(),
            start=start,
        )
        return resp

    async def _execute_pipeline(
        self,
        *,
        validated_request: LLMRequest | LLMStructuredRequest,
        is_structured: bool,
        schema_label: str | None = None,
    ) -> Any:
        self._ensure_not_closed()
        if self._router is not None:
            return await self._execute_routed(
                validated_request=validated_request,
                mode="structured" if is_structured else "text",
                schema_label=schema_label,
            )
        provider = self._get_provider()
        correlation_id = f"llm-{uuid.uuid4().hex[:12]}"
        start = time.monotonic()
        budget = self._token_budget_manager.estimate_budget(
            validated_request, default_max_output_tokens=self._settings.llm_max_output_tokens,
        )
        auth = self._execution_guard.authorize(
            settings=self._settings, provider=provider, quota_config=self._quota_config,
            quota_manager=self._quota_manager, request_budget=self._request_budget,
        )
        execution_mode = auth.execution_mode
        attempt_timeout = (
            validated_request.timeout_seconds
            if validated_request.timeout_seconds is not None
            else self._settings.llm_timeout_seconds
        )

        async def _attempt(effective_timeout: float) -> tuple[Any, LLMUsage | None]:
            req_for_attempt = (
                validated_request.model_copy(update={"timeout_seconds": effective_timeout})
                if getattr(provider, "manages_own_timeout", False)
                else validated_request
            )
            async with self._maybe_acquire_semaphore(provider):
                coro = (
                    provider.generate_structured(req_for_attempt)  # type: ignore[arg-type]
                    if is_structured
                    else provider.generate_text(req_for_attempt)
                )
                resp = await self._execute_with_timeout(provider, coro, effective_timeout)
                return resp, resp.usage

        try:
            response, retry_result = await self._retry_manager.execute(
                request_id=correlation_id, estimated_tokens=budget.reserved_tokens,
                attempt_timeout_seconds=attempt_timeout, operation=_attempt,
                quota_manager=self._quota_manager, budget_controller=self._budget_controller,
                is_external=(execution_mode == "live"),
            )
        except asyncio.CancelledError:
            raise
        except LLMServiceError as exc:
            self._record_failure_metrics(
                correlation_id=correlation_id, provider=provider, validated_request=validated_request,
                execution_mode=execution_mode, schema_label=schema_label, is_structured=is_structured,
                budget=budget, start=start, exc=exc,
            )
            raise
        except Exception as exc:
            wrapped = LLMServiceError(
                f"Unexpected LLMService failure: {type(exc).__name__}.",
                provider=provider.provider_name.value,
            )
            self._record_failure_metrics(
                correlation_id=correlation_id, provider=provider, validated_request=validated_request,
                execution_mode=execution_mode, schema_label=schema_label, is_structured=is_structured,
                budget=budget, start=start, exc=wrapped,
            )
            raise wrapped from exc

        self._record_success_metrics(
            correlation_id=correlation_id, response=response, validated_request=validated_request,
            execution_mode=execution_mode, schema_label=schema_label, is_structured=is_structured,
            budget=budget, retry_result=retry_result, start=start,
        )
        return response

    def _record_metrics(self, metrics: GenerationExecutionMetrics) -> None:
        self._metrics_by_request[metrics.request_id] = metrics
        # Keep compatibility dict snapshot bounded and secret-free.
        self.last_execution_metadata = {
            "request_id": metrics.request_id,
            "provider": metrics.provider,
            "model": metrics.model,
            "purpose": metrics.purpose,
            "execution_mode": metrics.execution_mode,
            "schema_name": metrics.schema_name,
            "validation_success": metrics.validation_success,
            "estimated_input_tokens": metrics.estimated_input_tokens,
            "reserved_tokens": metrics.reserved_tokens,
            "actual_total_tokens": metrics.actual_total_tokens,
            "quota_wait_seconds": metrics.quota_wait_seconds,
            "latency_ms": metrics.provider_latency_ms or metrics.total_execution_latency_ms,
            "retry_count": metrics.retry_count,
            "finish_reason": metrics.finish_reason,
            "error_category": metrics.error_category,
            "usage": {
                k: v
                for k, v in {
                    "prompt_tokens": metrics.actual_input_tokens,
                    "completion_tokens": metrics.actual_output_tokens,
                    "total_tokens": metrics.actual_total_tokens,
                }.items()
                if v is not None
            }
            if metrics.final_status == "completed"
            else None,
        }
        if metrics.final_status == "completed":
            logger.info(
                "LLM generation completed | request_id=%s provider=%s model=%s purpose=%s mode=%s schema=%s est_tokens=%d actual_tokens=%s retries=%d latency_ms=%.2f finish_reason=%s",
                metrics.request_id,
                metrics.provider,
                metrics.model,
                metrics.purpose,
                metrics.execution_mode,
                metrics.schema_name,
                metrics.estimated_input_tokens,
                metrics.actual_total_tokens,
                metrics.retry_count,
                metrics.total_execution_latency_ms,
                metrics.finish_reason,
            )
        else:
            logger.warning(
                "LLM generation failed | request_id=%s provider=%s model=%s purpose=%s mode=%s schema=%s est_tokens=%d latency_ms=%.2f error_category=%s",
                metrics.request_id,
                metrics.provider,
                metrics.model,
                metrics.purpose,
                metrics.execution_mode,
                metrics.schema_name,
                metrics.estimated_input_tokens,
                metrics.total_execution_latency_ms,
                metrics.error_category,
            )

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        """Validate, budget, authorize, and execute asynchronous text generation."""
        validated = (
            request
            if isinstance(request, LLMRequest)
            else LLMRequest.model_validate(request)
        )
        return await self._execute_pipeline(
            validated_request=validated,
            is_structured=False,
        )

    async def generate_with_tools(self, request: LLMToolRequest) -> LLMToolResponse:
        """Execute native tool calling through router or configured single provider."""
        self._ensure_not_closed()
        validated = request if isinstance(request, LLMToolRequest) else LLMToolRequest.model_validate(request)
        if self._router is not None:
            return await self._execute_routed(validated_request=validated, mode="tools")
        provider = self._get_provider()
        return await provider.generate_with_tools(validated)

    async def generate_structured(
        self,
        request: LLMStructuredRequest,
        response_model: type[BaseModel] | None = None,
    ) -> LLMStructuredResponse:
        """Execute structured generation with strict schema, quota, and retry controls."""
        validated = (
            request
            if isinstance(request, LLMStructuredRequest)
            else LLMStructuredRequest.model_validate(request)
        )
        target_schema = (
            response_model if response_model is not None else validated.response_schema
        )
        if not (isinstance(target_schema, type) and issubclass(target_schema, BaseModel)):
            raise LLMSchemaUnsupportedError(
                "LLMService structured generation requires a trusted Pydantic BaseModel class."
            )
        if response_model is not None and validated.response_schema is not response_model:
            validated = validated.model_copy(update={"response_schema": response_model})
        schema_label = validated.schema_name or target_schema.__name__
        return await self._execute_pipeline(
            validated_request=validated,
            is_structured=True,
            schema_label=schema_label,
        )

    async def generate_from_rendered_prompt(
        self,
        rendered: RenderedPrompt,
        *,
        request_id: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Convert a RenderedPrompt to LLMRequest and execute text generation."""
        req = rendered_prompt_to_llm_request(
            rendered,
            request_id=request_id,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )
        return await self.generate_text(req)

    async def generate_structured_from_rendered_prompt(
        self,
        rendered: RenderedPrompt,
        response_model: type[BaseModel],
        *,
        request_id: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMStructuredResponse:
        """Convert a RenderedPrompt to LLMStructuredRequest and execute structured generation."""
        req = rendered_prompt_to_structured_request(
            rendered,
            response_model,
            request_id=request_id,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )
        return await self.generate_structured(req, response_model=response_model)

    async def close(self) -> None:
        """Idempotently close owned provider, router, and quota manager resources."""
        if self._closed:
            return
        self._closed = True
        provider = self._provider
        self._provider = None
        if self._owns_provider and provider is not None:
            await provider.close()
        if self._router is not None:
            for r_prov in self._router._providers.values():
                await r_prov.close()
            for r_qm in set(self._router._quota_managers.values()):
                r_qm.close()
        if self._owns_quota_manager and self._quota_manager is not None:
            self._quota_manager.close()

    async def __aenter__(self) -> LLMService:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()
