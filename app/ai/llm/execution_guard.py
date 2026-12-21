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

    def _validate_policy_gates(self, settings: Settings, provider_val: str) -> list[str]:
        checks: list[str] = []
        if not settings.llm_live_enabled:
            raise LLMLiveDisabledError(
                "Live LLM execution is disabled (LLM_LIVE_ENABLED=false).",
                provider=provider_val,
            )
        checks.append("llm_live_enabled")
        if not self._phase_5_6_live_activation_unlocked:
            raise LLMLiveDisabledError(
                "Live LLM execution remains locked in Phase 5.6 until explicit live verification approval.",
                provider=provider_val,
            )
        checks.append("live_activation_unlocked")
        if not self._explicit_live_authorized:
            raise LLMLiveDisabledError(
                "Live LLM execution requires explicit trusted caller authorization.",
                provider=provider_val,
            )
        checks.append("explicit_trusted_authorization")
        if settings.llm_auto_fallback_enabled:
            raise LLMConfigurationError(
                "Automatic provider fallback must remain disabled for live execution.",
                provider=provider_val,
            )
        checks.append("auto_fallback_disabled")
        if not settings.llm_free_tier_only or not settings.llm_free_tier_confirmed:
            raise LLMLiveDisabledError(
                "Free-tier-only mode and explicit free-tier eligibility confirmation are required.",
                provider=provider_val,
            )
        checks.append("free_tier_confirmed")
        if not self._no_paid_billing_confirmed:
            raise LLMLiveDisabledError(
                "User confirmation that no paid billing account is attached is required.",
                provider=provider_val,
            )
        checks.append("no_paid_billing_confirmed")
        if self._require_zero_retries and settings.llm_max_retries != 0:
            raise LLMConfigurationError(
                "Automatic retries must be disabled (LLM_MAX_RETRIES=0) for live smoke verification.",
                provider=provider_val,
            )
        if self._require_zero_retries:
            checks.append("zero_retries_enforced")
        return checks

    def _validate_quota_and_budget(
        self,
        *,
        provider: BaseLLMProvider,
        quota_config: GenerationQuotaConfiguration | None,
        quota_manager: GenerationQuotaManager | None,
        request_budget: GenerationRequestBudget | None,
    ) -> list[str]:
        provider_val = provider.provider_name.value
        checks: list[str] = []
        if (
            quota_config is None
            or not quota_config.quota_verified
            or not any((quota_config.rpm_limit, quota_config.tpm_limit, quota_config.rpd_limit))
        ):
            raise LLMLiveDisabledError(
                "Confirmed project-specific generation quota limits are required before live execution.",
                provider=provider_val,
            )
        checks.append("quota_config_verified")
        if quota_manager is None:
            raise LLMLiveDisabledError(
                "GenerationQuotaManager and persistent usage ledger are required for live execution.",
                provider=provider_val,
            )
        checks.append("quota_manager_active")
        if request_budget is None or request_budget.max_requests < 1:
            raise LLMRequestBudgetExhaustedError(
                "Live execution requires a positive external request budget.",
                provider=provider_val,
            )
        if self._max_live_requests_cap is not None and request_budget.max_requests > self._max_live_requests_cap:
            raise LLMRequestBudgetExhaustedError(
                f"Live request budget ({request_budget.max_requests}) exceeds cap ({self._max_live_requests_cap}).",
                provider=provider_val,
            )
        if request_budget.remaining_requests < 1:
            raise LLMRequestBudgetExhaustedError("External request budget is exhausted.", provider=provider_val)
        checks.append("request_budget_available")
        if provider.provider_name != LLMProviderName.GEMINI or not provider.model_name.strip():
            raise LLMConfigurationError(
                "Live execution requires a verified Gemini provider and model.",
                provider=provider_val,
            )
        checks.append("verified_provider_and_model")
        return checks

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

        checks = self._validate_policy_gates(settings, provider.provider_name.value)
        checks.extend(
            self._validate_quota_and_budget(
                provider=provider,
                quota_config=quota_config,
                quota_manager=quota_manager,
                request_budget=request_budget,
            )
        )
        return LiveExecutionAuthorization(
            authorized=True,
            execution_mode="live",
            provider=provider.provider_name.value,
            model=provider.model_name,
            reason="All live execution gates satisfied.",
            checks_passed=tuple(checks),
        )

    def authorize_multi_provider(self, settings: Settings) -> list[LLMProviderName]:
        """Validate global and per-provider gates for multi-LLM live execution."""
        if not settings.multi_llm_enabled:
            raise LLMLiveDisabledError("Multi-LLM routing is disabled (MULTI_LLM_ENABLED=false).")
        if not settings.llm_live_enabled or not settings.llm_live_explicit_authorized:
            raise LLMLiveDisabledError("Live multi-LLM execution requires explicit authorization.")
        if not settings.llm_free_tier_only or not settings.llm_free_tier_confirmed or not settings.llm_no_paid_billing_confirmed:
            raise LLMLiveDisabledError("Free-tier-only and no-paid-billing confirmations are required.")
        if settings.multi_llm_live_max_requests < 1:
            raise LLMRequestBudgetExhaustedError("MULTI_LLM_LIVE_MAX_REQUESTS must be >= 1 for live multi-LLM.")
        eligible: list[LLMProviderName] = []
        if self._is_gemini_eligible(settings):
            eligible.append(LLMProviderName.GEMINI)
        if self._is_openai_compat_eligible(settings, "groq"):
            eligible.append(LLMProviderName.GROQ)
        if self._is_openai_compat_eligible(settings, "nvidia"):
            eligible.append(LLMProviderName.NVIDIA)
        if not eligible:
            raise LLMLiveDisabledError("No verified, free-tier-eligible LLM providers are enabled for live routing.")
        return eligible

    @staticmethod
    def _is_gemini_eligible(settings: Settings) -> bool:
        has_key = settings.gemini_api_key is not None and bool(settings.gemini_api_key.get_secret_value().strip())
        has_limits = any((settings.llm_generation_rpm_limit, settings.llm_generation_tpm_limit, settings.llm_generation_rpd_limit))
        return (
            settings.llm_provider == "gemini"
            and bool(settings.llm_model.strip())
            and has_key
            and settings.llm_generation_quota_verified
            and has_limits
        )

    @staticmethod
    def _is_nvidia_local_caps_eligible(settings: Settings) -> bool:
        """Authorize NVIDIA via explicit application-imposed caps when provider quotas are undocumented."""
        has_key = settings.nvidia_api_key is not None and bool(settings.nvidia_api_key.get_secret_value().strip())
        model = (settings.nvidia_llm_model or "").strip()
        caps = (
            settings.nvidia_rpm_limit,
            settings.nvidia_tpm_limit,
            settings.nvidia_rpd_limit,
            settings.nvidia_tpd_limit,
        )
        has_all_caps = all(cap is not None and cap >= 1 for cap in caps)
        return (
            settings.nvidia_enabled
            and has_key
            and bool(model)
            and settings.nvidia_account_verified
            and settings.nvidia_free_tier_confirmed
            and settings.nvidia_no_paid_billing_confirmed
            and settings.nvidia_local_quota_caps_enabled
            and settings.nvidia_local_quota_caps_approved
            and has_all_caps
        )

    @staticmethod
    def _is_openai_compat_eligible(settings: Settings, name: str) -> bool:
        enabled = bool(getattr(settings, f"{name}_enabled"))
        if not enabled:
            return False
        if name == "nvidia" and not settings.nvidia_quota_verified:
            return LiveExecutionGuard._is_nvidia_local_caps_eligible(settings)
        secret = getattr(settings, f"{name}_api_key")
        model = (getattr(settings, f"{name}_llm_model") or "").strip()
        has_key = secret is not None and bool(secret.get_secret_value().strip())
        has_limits = any((
            getattr(settings, f"{name}_rpm_limit"),
            getattr(settings, f"{name}_tpm_limit"),
            getattr(settings, f"{name}_rpd_limit"),
        ))
        return (
            has_key
            and bool(model)
            and bool(getattr(settings, f"{name}_account_verified"))
            and bool(getattr(settings, f"{name}_free_tier_confirmed"))
            and bool(getattr(settings, f"{name}_no_paid_billing_confirmed"))
            and bool(getattr(settings, f"{name}_quota_verified"))
            and has_limits
        )
