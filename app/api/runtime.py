"""Phase 10 / 13B.4 Runtime dependency wiring for FastAPI lifespan."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from app.ai.agents.mcp_client import MCPClientGateway
from app.ai.agents.nodes import WorkflowDependencies
from app.ai.core.adaptive_difficulty import AdaptiveDifficultyEngine
from app.ai.core.answer_analyzer import CandidateAnswerAnalyzer
from app.ai.core.competency_extractor import CompetencyExtractor
from app.ai.core.decision_explanation import DecisionExplanationGenerator
from app.ai.core.jd_analyzer import JobDescriptionAnalyzer
from app.ai.core.off_topic_detector import OffTopicDetector
from app.ai.core.rubric_evaluator import RubricEvaluator
from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.capabilities import CapabilitySource, ModelCapabilityDeclaration, ProviderCapabilityRegistry
from app.ai.llm.circuit_breaker import CircuitBreakerConfig, CircuitBreakerRegistry
from app.ai.llm.exceptions import (
    LLMConfigurationError,
    LLMLiveDisabledError,
    LLMRequestBudgetExhaustedError,
)
from app.ai.llm.execution_guard import LiveExecutionGuard
from app.ai.llm.factory import LLMProviderFactory
from app.ai.llm.quota_manager import GenerationQuotaManager
from app.ai.llm.retry_manager import RequestBudgetController
from app.ai.llm.router import MultiLLMRouter
from app.config import Settings
from app.mcp.dependencies import create_mcp_dependencies
from app.mcp.server import create_mcp_server
from app.schemas.llm import LLMModelInfo, LLMProviderName, LLMRequest, LLMResponse, LLMStructuredRequest, LLMStructuredResponse
from app.schemas.llm_quota import GenerationQuotaConfiguration, GenerationRequestBudget
from app.services.llm_service import LLMService


class _PersistentAcceptanceBudget:
    """Atomic JSON store for bounded live acceptance generation and embedding caps."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        self._data = self._load()

    def _load(self) -> dict[str, int]:
        if not self._path.exists():
            return {"generation_consumed": 0, "embedding_consumed": 0}
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        return {
            "generation_consumed": max(0, int(raw.get("generation_consumed", 0))),
            "embedding_consumed": max(0, int(raw.get("embedding_consumed", 0))),
        }

    def _save(self) -> None:
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)

    @property
    def generation_consumed(self) -> int:
        return self._data["generation_consumed"]

    @property
    def embedding_consumed(self) -> int:
        return self._data["embedding_consumed"]

    async def consume(self, key: str, *, max_requests: int, label: str) -> None:
        async with self._lock:
            self._data = self._load()
            consumed = self._data[key]
            if consumed >= max_requests:
                raise LLMRequestBudgetExhaustedError(
                    f"Local persistent acceptance budget '{self._path.name}' exhausted for {label} ({consumed}/{max_requests}).",
                    provider="gemini",
                )
            self._data[key] += 1
            self._save()


class PersistentRequestBudgetController(RequestBudgetController):
    """Shared RequestBudgetController backed by an atomic JSON acceptance ledger."""

    def __init__(self, budget: GenerationRequestBudget, *, store: _PersistentAcceptanceBudget) -> None:
        super().__init__(budget)
        self._store = store

    async def consume_attempt(self, *, is_external: bool) -> None:
        async with self._lock:
            if not is_external:
                self.budget.mocked_invocations += 1
                return
            await self._store.consume("generation_consumed", max_requests=self.budget.max_requests, label="multi-llm")
            self.budget.consumed_external_requests = self._store.generation_consumed


class _PersistentBudgetLLMProvider(BaseLLMProvider):
    """Counts every external LLM attempt (including retries) in persistent budget."""

    def __init__(self, inner: BaseLLMProvider, *, store: _PersistentAcceptanceBudget, max_requests: int) -> None:
        self._inner = inner
        self._store = store
        self._max_requests = max_requests

    @property
    def provider_name(self) -> LLMProviderName:
        return self._inner.provider_name

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        await self._store.consume("generation_consumed", max_requests=self._max_requests, label="generation")
        return await self._inner.generate_text(request)

    async def generate_structured(self, request: LLMStructuredRequest[Any]) -> LLMStructuredResponse[Any]:
        await self._store.consume("generation_consumed", max_requests=self._max_requests, label="generation")
        return await self._inner.generate_structured(request)

    def get_model_info(self, model: str | None = None) -> LLMModelInfo:
        return self._inner.get_model_info(model)

    async def close(self) -> None:
        await self._inner.close()


class _BoundedEmbeddingProvider:
    """Enforces a persistent per-acceptance live embedding request budget."""

    def __init__(self, inner: Any, *, max_requests: int, store: _PersistentAcceptanceBudget | None = None) -> None:
        self._inner = inner
        self._max_requests = max_requests
        self._store = store
        self._used = 0
        self._lock = asyncio.Lock()

    @property
    def requests_used(self) -> int:
        return self._store.embedding_consumed if self._store is not None else self._used

    async def _reserve(self) -> None:
        if self._store is not None:
            await self._store.consume("embedding_consumed", max_requests=self._max_requests, label="embedding")
            return
        async with self._lock:
            if self._used >= self._max_requests:
                raise LLMRequestBudgetExhaustedError("Live embedding request budget exhausted.", provider="gemini")
            self._used += 1

    async def embed_query(self, text: str) -> list[float]:
        await self._reserve()
        return await self._inner.embed_query(text)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        await self._reserve()
        return await self._inner.embed_documents(texts)


def validate_live_runtime_authorization(settings: Settings) -> None:
    """Fail closed unless explicit owner authorization, free-tier, and budgets are valid."""
    if not settings.llm_live_enabled:
        return
    if settings.llm_provider != "gemini" or not settings.llm_model.strip():
        raise LLMConfigurationError("Live execution requires LLM_PROVIDER='gemini' and a valid LLM_MODEL.")
    if settings.llm_auto_fallback_enabled:
        raise LLMConfigurationError("LLM_AUTO_FALLBACK_ENABLED must remain false for live execution.")
    if not settings.llm_live_explicit_authorized:
        raise LLMLiveDisabledError("LLM_LIVE_EXPLICIT_AUTHORIZED=true is required for live execution.", provider="gemini")
    if not settings.llm_free_tier_only or not settings.llm_free_tier_confirmed or not settings.llm_no_paid_billing_confirmed:
        raise LLMLiveDisabledError("Free-tier confirmation and no-paid-billing confirmation are required.", provider="gemini")
    try:
        settings.require_gemini_api_key()
    except ValueError as exc:
        raise LLMConfigurationError("GEMINI_API_KEY is required for live execution.", provider="gemini") from exc
    if not settings.llm_generation_quota_verified or not any(
        (settings.llm_generation_rpm_limit, settings.llm_generation_tpm_limit, settings.llm_generation_rpd_limit)
    ):
        raise LLMLiveDisabledError("Verified generation quota limits are required for live execution.", provider="gemini")
    if settings.llm_live_max_requests < 1:
        raise LLMRequestBudgetExhaustedError("LLM_LIVE_MAX_REQUESTS must be >= 1 for live execution.", provider="gemini")
    if not settings.embedding_quota_verified or settings.embedding_live_max_requests < 1:
        raise LLMLiveDisabledError("Verified embedding quota and EMBEDDING_LIVE_MAX_REQUESTS >= 1 are required.", provider="gemini")
    if not any((settings.embedding_rpm_limit, settings.embedding_tpm_limit, settings.embedding_rpd_limit)):
        raise LLMLiveDisabledError("Embedding RPM/TPM/RPD limits must be configured for live execution.", provider="gemini")


def _build_multi_llm_capabilities(settings: Settings) -> ProviderCapabilityRegistry:
    reg = ProviderCapabilityRegistry()
    for pname, model, strict_ok, tools_ok, acct_ok in (
        (LLMProviderName.GEMINI, settings.llm_model, True, True, settings.llm_free_tier_confirmed),
        (LLMProviderName.GROQ, settings.groq_llm_model or "", settings.groq_strict_schema_verified, settings.groq_tool_calling_verified, settings.groq_account_verified),
        (LLMProviderName.NVIDIA, settings.nvidia_llm_model or "", settings.nvidia_strict_schema_verified, settings.nvidia_tool_calling_verified, settings.nvidia_account_verified),
    ):
        if model.strip():
            base = reg.resolve(pname, model)
            reg.register(
                ModelCapabilityDeclaration(
                    provider=pname, model=model.strip(), supports_text=True,
                    supports_json_object=base.supports_json_object or strict_ok,
                    supports_strict_json_schema=strict_ok, supports_function_calling=tools_ok,
                    supports_tool_calling=tools_ok, supports_system_instruction=base.supports_system_instruction,
                    context_window=base.context_window, max_output_tokens=base.max_output_tokens,
                    source=CapabilitySource.ACCOUNT_VERIFIED if acct_ok else base.source,
                    account_verified=acct_ok,
                )
            )
    return reg


def _build_provider_quota_cfg(settings: Settings, pname: LLMProviderName) -> GenerationQuotaConfiguration:
    if pname == LLMProviderName.GEMINI:
        return GenerationQuotaConfiguration(
            provider="gemini", model=settings.llm_model, quota_bucket_id=f"gemini:default:{settings.llm_model}",
            rpm_limit=settings.llm_generation_rpm_limit, tpm_limit=settings.llm_generation_tpm_limit,
            rpd_limit=settings.llm_generation_rpd_limit, tpd_limit=settings.llm_generation_tpd_limit,
            safety_margin=settings.llm_quota_safety_margin,
            max_wait_seconds=settings.llm_max_quota_wait_seconds, quota_verified=settings.llm_generation_quota_verified,
        )
    prefix = pname.value
    model = (getattr(settings, f"{prefix}_llm_model") or "").strip()
    return GenerationQuotaConfiguration(
        provider=prefix, model=model, quota_bucket_id=getattr(settings, f"{prefix}_quota_scope"),
        rpm_limit=getattr(settings, f"{prefix}_rpm_limit"), tpm_limit=getattr(settings, f"{prefix}_tpm_limit"),
        rpd_limit=getattr(settings, f"{prefix}_rpd_limit"), tpd_limit=getattr(settings, f"{prefix}_tpd_limit"),
        daily_reset_timezone=getattr(settings, f"{prefix}_daily_reset_timezone"),
        safety_margin=settings.llm_quota_safety_margin,
        max_wait_seconds=settings.llm_max_quota_wait_seconds, quota_verified=bool(getattr(settings, f"{prefix}_quota_verified")),
    )


def build_authorized_multi_llm_service(
    settings: Settings,
    *,
    factory: LLMProviderFactory | None = None,
    providers: dict[LLMProviderName, BaseLLMProvider] | None = None,
    quota_managers: dict[LLMProviderName, GenerationQuotaManager] | None = None,
) -> LLMService:
    """Build routed multi-provider LLMService with shared persistent budget and per-scope quotas."""
    guard = LiveExecutionGuard(
        explicit_live_authorized=settings.llm_live_explicit_authorized,
        phase_5_6_live_activation_unlocked=True,
        no_paid_billing_confirmed=settings.llm_no_paid_billing_confirmed,
    )
    eligible = guard.authorize_multi_provider(settings)
    capabilities = _build_multi_llm_capabilities(settings)
    prov_factory = factory or LLMProviderFactory(capability_registry=capabilities)
    built_providers: dict[LLMProviderName, BaseLLMProvider] = dict(providers or {})
    built_qms: dict[LLMProviderName, GenerationQuotaManager] = dict(quota_managers or {})
    qms_by_bucket: dict[str, GenerationQuotaManager] = {}
    store = _PersistentAcceptanceBudget(Path(settings.llm_usage_ledger_path) / settings.multi_llm_budget_filename)
    budget = GenerationRequestBudget(
        scope_id="multi-llm-acceptance", max_requests=settings.multi_llm_live_max_requests,
        consumed_external_requests=store.generation_consumed,
    )
    try:
        for pname in eligible:
            if pname not in built_providers:
                built_providers[pname] = prov_factory.create_provider(
                    settings, provider_override=pname, live_quota_authorized=True
                )
            if pname not in built_qms:
                qcfg = _build_provider_quota_cfg(settings, pname)
                if qcfg.quota_bucket_id not in qms_by_bucket:
                    qms_by_bucket[qcfg.quota_bucket_id] = GenerationQuotaManager(
                        qcfg, ledger_dir=settings.llm_usage_ledger_path, execution_mode="live"
                    )
                built_qms[pname] = qms_by_bucket[qcfg.quota_bucket_id]
        breakers = CircuitBreakerRegistry(
            CircuitBreakerConfig(
                failure_threshold=settings.llm_circuit_failure_threshold,
                cooldown_seconds=settings.llm_circuit_cooldown_seconds,
            )
        )
        router = MultiLLMRouter(
            providers=built_providers,
            budget_controller=PersistentRequestBudgetController(budget, store=store),
            capability_registry=capabilities,
            circuit_breakers=breakers,
            quota_managers=built_qms,
        )
        return LLMService(settings=settings, request_budget=budget, execution_guard=guard, router=router)
    except Exception:
        for qm in set(qms_by_bucket.values()):
            qm.close()
        raise


def build_authorized_live_llm_service(
    settings: Settings,
    *,
    provider: BaseLLMProvider | None = None,
    quota_manager: GenerationQuotaManager | None = None,
) -> LLMService:
    """Build LLMService wired with fail-closed offline defaults or authorized live budgets."""
    if not settings.llm_live_enabled:
        return LLMService(settings=settings, provider=provider, quota_manager=quota_manager)
    if settings.multi_llm_enabled and provider is None:
        return build_authorized_multi_llm_service(settings)
    validate_live_runtime_authorization(settings)
    quota_cfg = GenerationQuotaConfiguration(
        provider=settings.llm_provider, model=settings.llm_model,
        quota_bucket_id=f"{settings.llm_provider}:default:{settings.llm_model}",
        rpm_limit=settings.llm_generation_rpm_limit, tpm_limit=settings.llm_generation_tpm_limit,
        rpd_limit=settings.llm_generation_rpd_limit, tpd_limit=settings.llm_generation_tpd_limit,
        safety_margin=settings.llm_quota_safety_margin, max_wait_seconds=settings.llm_max_quota_wait_seconds,
        quota_verified=settings.llm_generation_quota_verified,
    )
    qm = quota_manager or GenerationQuotaManager(quota_cfg, ledger_dir=settings.llm_usage_ledger_path, execution_mode="live")
    try:
        store = _PersistentAcceptanceBudget(Path(settings.llm_usage_ledger_path) / "live_acceptance_budget.json")
        budget = GenerationRequestBudget(
            scope_id="live-acceptance", max_requests=settings.llm_live_max_requests,
            consumed_external_requests=store.generation_consumed,
        )
        guard = LiveExecutionGuard(
            explicit_live_authorized=True, phase_5_6_live_activation_unlocked=True, no_paid_billing_confirmed=True,
            require_zero_retries=(settings.llm_max_retries == 0), max_live_requests_cap=settings.llm_live_max_requests,
        )
        raw_provider = provider or LLMProviderFactory().create_provider(
            settings,
            live_quota_authorized=True,
        )
        wrapped_provider = _PersistentBudgetLLMProvider(raw_provider, store=store, max_requests=settings.llm_live_max_requests)
        svc = LLMService(
            settings=settings, provider=wrapped_provider, quota_config=quota_cfg,
            quota_manager=qm, request_budget=budget, execution_guard=guard,
        )
    except Exception:
        if quota_manager is None:
            qm.close()
        raise
    if quota_manager is None:
        svc._owns_quota_manager = True
    return svc


async def build_runtime_workflow_deps(settings: Settings) -> WorkflowDependencies:
    """Assemble shared WorkflowDependencies for FastAPI lifespan."""
    llm_service = build_authorized_live_llm_service(settings)
    try:
        mcp_deps = await create_mcp_dependencies(initialize_db=False)
        if settings.llm_live_enabled and mcp_deps.embedding_provider is not None:
            store = _PersistentAcceptanceBudget(Path(settings.llm_usage_ledger_path) / "live_acceptance_budget.json")
            mcp_deps.embedding_provider = _BoundedEmbeddingProvider(
                mcp_deps.embedding_provider,
                max_requests=settings.embedding_live_max_requests,
                store=store,
            )
        mcp_gateway = MCPClientGateway(create_mcp_server(deps=mcp_deps))
        return WorkflowDependencies(
            jd_analyzer=JobDescriptionAnalyzer(llm_service=llm_service),
            competency_extractor=CompetencyExtractor(),
            answer_analyzer=CandidateAnswerAnalyzer(llm_service=llm_service),
            rubric_evaluator=RubricEvaluator(),
            difficulty_engine=AdaptiveDifficultyEngine(),
            off_topic_detector=OffTopicDetector(),
            explanation_generator=DecisionExplanationGenerator(),
            mcp_gateway=mcp_gateway,
        )
    except Exception:
        await llm_service.close()
        raise


def verify_interview_runtime_readiness(app_instance: Any) -> dict[str, bool]:
    """Verify all required interview runtime components are initialized on app.state."""
    checks = {
        "interview_workflow_service": getattr(app_instance.state, "interview_workflow_service", None) is not None,
        "checkpoint_manager": getattr(app_instance.state, "checkpoint_manager", None) is not None,
        "persistence_repos": getattr(app_instance.state, "persistence_repos", None) is not None,
        "interview_access_service": getattr(app_instance.state, "interview_access_service", None) is not None,
        "voice_session_manager": getattr(app_instance.state, "voice_session_manager", None) is not None,
    }
    missing = [name for name, ok in checks.items() if not ok]
    if missing:
        raise RuntimeError(f"Interview runtime incomplete; missing: {', '.join(missing)}.")
    return checks
