"""Fail-closed LiveExecutionGuard enforcing free-tier and quota gates."""

from __future__ import annotations

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.exceptions import (
    LLMConfigurationError,
    LLMLiveDisabledError,
    LLMRequestBudgetExhaustedError,
)
from app.ai.llm.quota_manager import GenerationQuotaManager
from app.config import Settings
from app.schemas.llm import LLMProviderName
from app.schemas.llm_quota import (
    GenerationQuotaConfiguration,
    GenerationRequestBudget,
    LiveExecutionAuthorization,
)


class LiveExecutionGuard:
    """Authorizes offline mocked vs. live generation under fail-closed policies.

    Note: Local configuration alone cannot guarantee upstream provider billing
    behavior; billing protection also depends on Google AI Studio project setup.
    """

    def __init__(
        self,
        *,
        explicit_live_authorized: bool = False,
        phase_5_6_live_activation_unlocked: bool = False,
        no_paid_billing_confirmed: bool = False,
        require_zero_retries: bool = False,
        max_live_requests_cap: int | None = None,
    ) -> None:
        # Phase 5.6+ preserves an explicit live activation lock until user approval.
        self._explicit_live_authorized = explicit_live_authorized
        self._phase_5_6_live_activation_unlocked = phase_5_6_live_activation_unlocked
        self._no_paid_billing_confirmed = no_paid_billing_confirmed
        self._require_zero_retries = require_zero_retries
        self._max_live_requests_cap = max_live_requests_cap

    @staticmethod
    def is_offline_mock_provider(provider: BaseLLMProvider) -> bool:
        if provider.provider_name == LLMProviderName.MOCK:
            return True
        is_mock_fn = getattr(provider, "_is_offline_mock_execution", None)
        return bool(callable(is_mock_fn) and is_mock_fn())

    def authorize(
        self,
        *,
        settings: Settings,
        provider: BaseLLMProvider,
        quota_config: GenerationQuotaConfiguration | None,
        quota_manager: GenerationQuotaManager | None,
        request_budget: GenerationRequestBudget | None,
    ) -> LiveExecutionAuthorization:
        """Evaluate execution authorization and fail closed for unverified live calls."""
        if self.is_offline_mock_provider(provider) and not settings.llm_live_enabled:
            return LiveExecutionAuthorization(
                authorized=True,
                execution_mode="offline_mocked",
                provider=provider.provider_name.value,
                model=provider.model_name,
                reason="Isolated offline mock execution authorized.",
                checks_passed=("offline_mock_provider", "llm_live_disabled"),
            )

        checks: list[str] = []
        if not settings.llm_live_enabled:
            raise LLMLiveDisabledError(
                "Live LLM execution is disabled (LLM_LIVE_ENABLED=false).",
                provider=provider.provider_name.value,
            )
        checks.append("llm_live_enabled")

        if not self._phase_5_6_live_activation_unlocked:
            raise LLMLiveDisabledError(
                "Live LLM execution remains locked in Phase 5.6 until explicit live verification approval.",
                provider=provider.provider_name.value,
            )
        checks.append("live_activation_unlocked")

        if not self._explicit_live_authorized:
            raise LLMLiveDisabledError(
                "Live LLM execution requires explicit trusted caller authorization.",
                provider=provider.provider_name.value,
            )
        checks.append("explicit_trusted_authorization")

        if settings.llm_auto_fallback_enabled:
            raise LLMConfigurationError(
                "Automatic provider fallback must remain disabled for live execution.",
                provider=provider.provider_name.value,
            )
        checks.append("auto_fallback_disabled")

        if not settings.llm_free_tier_only or not settings.llm_free_tier_confirmed:
            raise LLMLiveDisabledError(
                "Free-tier-only mode and explicit free-tier eligibility confirmation are required.",
                provider=provider.provider_name.value,
            )
        checks.append("free_tier_confirmed")

        if not self._no_paid_billing_confirmed:
            raise LLMLiveDisabledError(
                "User confirmation that no paid billing account is attached is required.",
                provider=provider.provider_name.value,
            )
        checks.append("no_paid_billing_confirmed")

        if self._require_zero_retries and settings.llm_max_retries != 0:
            raise LLMConfigurationError(
                "Automatic retries must be disabled (LLM_MAX_RETRIES=0) for live smoke verification.",
                provider=provider.provider_name.value,
            )
        if self._require_zero_retries:
            checks.append("zero_retries_enforced")

        if (
            quota_config is None
            or not quota_config.quota_verified
            or not any(
                (quota_config.rpm_limit, quota_config.tpm_limit, quota_config.rpd_limit)
            )
        ):
            raise LLMLiveDisabledError(
                "Confirmed project-specific generation quota limits are required before live execution.",
                provider=provider.provider_name.value,
            )
        checks.append("quota_config_verified")

        if quota_manager is None:
            raise LLMLiveDisabledError(
                "GenerationQuotaManager and persistent usage ledger are required for live execution.",
                provider=provider.provider_name.value,
            )
        checks.append("quota_manager_active")

        if request_budget is None or request_budget.max_requests < 1:
            raise LLMRequestBudgetExhaustedError(
                "Live execution requires a positive external request budget.",
                provider=provider.provider_name.value,
            )
        if (
            self._max_live_requests_cap is not None
            and request_budget.max_requests > self._max_live_requests_cap
        ):
            raise LLMRequestBudgetExhaustedError(
                f"Live request budget ({request_budget.max_requests}) exceeds cap ({self._max_live_requests_cap}).",
                provider=provider.provider_name.value,
            )
        if request_budget.remaining_requests < 1:
            raise LLMRequestBudgetExhaustedError(
                "External request budget is exhausted.",
                provider=provider.provider_name.value,
            )
        checks.append("request_budget_available")

        if provider.provider_name != LLMProviderName.GEMINI or not provider.model_name.strip():
            raise LLMConfigurationError(
                "Live execution requires a verified Gemini provider and model.",
                provider=provider.provider_name.value,
            )
        checks.append("verified_provider_and_model")

        return LiveExecutionAuthorization(
            authorized=True,
            execution_mode="live",
            provider=provider.provider_name.value,
            model=provider.model_name,
            reason="All live execution gates satisfied.",
            checks_passed=tuple(checks),
        )
