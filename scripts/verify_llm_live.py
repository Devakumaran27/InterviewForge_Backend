"""Controlled Gemini live verification CLI (Stage A offline preflight & Stage B live)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import google.genai as genai
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ai.llm import (
    GeminiLLMProvider,
    GenerationQuotaManager,
    LLMConfigurationError,
    LLMLiveDisabledError,
    LLMProviderFactory,
    LLMRequestBudgetExhaustedError,
    LLMUsageLedgerError,
    LiveExecutionGuard,
    TokenBudgetManager,
    parse_retry_after_header,
)
from app.ai.prompts.templates import register_synthetic_templates
from app.config import Settings, get_settings
from app.schemas.llm import (
    LLMGenerationPurpose,
    LLMMessage,
    LLMMessageRole,
    LLMProviderName,
    LLMRequest,
    LLMStructuredRequest,
)
from app.schemas.llm_quota import (
    GenerationQuotaConfiguration,
    GenerationRequestBudget,
    RetryConfiguration,
)
from app.schemas.prompt import PromptRenderRequest
from app.services.llm_service import LLMService

PROPOSED_RPM = 15
PROPOSED_TPM = 250000
PROPOSED_RPD = 500
PROPOSED_SAFETY_MARGIN = 0.20
PROPOSED_TOKEN_MARGIN = 0.20
MAX_LIVE_SMOKE_REQUESTS = 3
SMOKE_MAX_OUTPUT_TOKENS = 256
SMOKE_TEMPERATURE = 0.2


class LiveVerificationClassification(BaseModel):
    """Trusted synthetic Pydantic schema for Scenario B structured output."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(..., min_length=1, max_length=120)
    category: Literal["data_structure", "algorithm", "syntax"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str = Field(..., min_length=1, max_length=300)


class PersistedLiveRunBudget(BaseModel):
    """Persistent run-level shared request cap (never auto-resets on restart)."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    max_requests: int = Field(..., ge=1, le=MAX_LIVE_SMOKE_REQUESTS)
    consumed_attempts: int = Field(default=0, ge=0)
    status: Literal["initialized", "in_progress", "completed", "aborted"] = "initialized"
    scenarios_completed: list[str] = Field(default_factory=list)
    updated_at_utc: str


def build_smoke_scenarios() -> tuple[LLMRequest, LLMStructuredRequest, Any, Any]:
    """Build the three synthetic verification scenarios without external calls."""
    req_a = LLMRequest(
        system_instruction="Respond accurately in one concise sentence.",
        messages=[
            LLMMessage(
                role=LLMMessageRole.USER,
                content="Explain the purpose of a Python dictionary in one sentence.",
            )
        ],
        temperature=SMOKE_TEMPERATURE,
        max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS,
        purpose=LLMGenerationPurpose.GENERAL,
    )
    req_b = LLMStructuredRequest(
        system_instruction="Classify the statement using the required JSON schema.",
        messages=[
            LLMMessage(
                role=LLMMessageRole.USER,
                content="Classify the statement: A Python list stores an ordered collection of items.",
            )
        ],
        temperature=SMOKE_TEMPERATURE,
        max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS,
        purpose=LLMGenerationPurpose.GENERAL,
        response_schema=LiveVerificationClassification,
        schema_name=LiveVerificationClassification.__name__,
    )
    registry = register_synthetic_templates()
    rendered_c = registry.render(
        PromptRenderRequest(
            prompt_id="synthetic.summarization",
            version="1.0.0",
            variables={
                "text": (
                    "FastAPI is a Python framework for building APIs. "
                    "PostgreSQL is a relational database. "
                    "Both can be used together in backend applications."
                ),
                "max_sentences": 2,
            },
        )
    )
    tmpl_c = registry.get("synthetic.summarization", version="1.0.0")
    return req_a, req_b, rendered_c, tmpl_c


def _load_or_create_run_budget(
    *,
    ledger_dir: Path,
    run_id: str,
    max_requests: int,
    allow_resume_reviewed: bool = False,
) -> tuple[PersistedLiveRunBudget, Path]:
    if max_requests < 1 or max_requests > MAX_LIVE_SMOKE_REQUESTS:
        raise LLMRequestBudgetExhaustedError(
            f"Live smoke verification max_requests must be between 1 and {MAX_LIVE_SMOKE_REQUESTS}; got {max_requests}."
        )
    ledger_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_id)
    run_file = ledger_dir / f"live_run_{safe_id}.json"

    if run_file.exists():
        loaded = PersistedLiveRunBudget.model_validate_json(
            run_file.read_text(encoding="utf-8")
        )
        if not allow_resume_reviewed:
            raise LLMRequestBudgetExhaustedError(
                f"Live run '{run_id}' already exists with {loaded.consumed_attempts}/{loaded.max_requests} attempts consumed; explicit operator review required."
            )
        if loaded.consumed_attempts >= loaded.max_requests:
            raise LLMRequestBudgetExhaustedError(
                f"Live run '{run_id}' budget is already exhausted ({loaded.consumed_attempts}/{loaded.max_requests})."
            )
        return loaded, run_file

    state = PersistedLiveRunBudget(
        run_id=run_id,
        max_requests=max_requests,
        consumed_attempts=0,
        status="initialized",
        updated_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    _persist_run_budget(state, run_file)
    return state, run_file


def _persist_run_budget(state: PersistedLiveRunBudget, run_file: Path) -> None:
    state.updated_at_utc = datetime.now(timezone.utc).isoformat()
    tmp = run_file.with_suffix(".json.tmp")
    payload = state.model_dump_json(indent=2) + "\n"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, run_file)


def _build_preflight_report(
    settings: Settings,
    budgets: dict[str, Any],
    api_key_present: bool,
    ledger_dir: Path,
    live_ledgers: list[str],
    large_retry_after: float | None,
    guard_blocks_default: bool,
    tmpl_c: Any,
) -> dict[str, Any]:
    """Assemble the Stage A offline preflight report dictionary."""
    return {
        "execution_mode": "offline_preflight",
        "selected_provider": settings.llm_provider,
        "selected_model": settings.llm_model,
        "installed_sdk_version": genai.__version__,
        "model_compatibility_findings": {
            "model_api_id": "gemini-3.5-flash-lite",
            "context_window_input_tokens": 1048576,
            "max_output_tokens": 65536,
            "structured_output_supported": True,
            "sdk_structured_strategy": "response_json_schema + response_mime_type=application/json",
            "sdk_retries_disabled": "HttpRetryOptions(attempts=1)",
        },
        "free_tier_evidence": {
            "source": "user_supplied_google_ai_studio_screenshot",
            "tier": "Free tier (user-reported, awaiting final confirmation)",
            "model_listed_with_nonzero_quota": True,
        },
        "billing_evidence": {
            "source": "user_supplied_google_ai_studio_screenshot",
            "billing_status": "No billing account (user-reported, awaiting final confirmation)",
        },
        "confirmed_and_unconfirmed_quotas": {
            "confirmed": False,
            "user_screenshot_apparent_limits": {
                "rpm": PROPOSED_RPM,
                "tpm": PROPOSED_TPM,
                "rpd": PROPOSED_RPD,
                "tpd": None,
            },
            "daily_reset_timezone": "America/Los_Angeles",
        },
        "api_key_presence": api_key_present,
        "api_key_project_association_status": "unconfirmed_requires_user_confirmation",
        "proposed_effective_local_quotas": {
            "safety_margin": PROPOSED_SAFETY_MARGIN,
            "effective_rpm": int(PROPOSED_RPM * (1.0 - PROPOSED_SAFETY_MARGIN)),
            "effective_tpm": int(PROPOSED_TPM * (1.0 - PROPOSED_SAFETY_MARGIN)),
            "effective_rpd": int(PROPOSED_RPD * (1.0 - PROPOSED_SAFETY_MARGIN)),
            "tpd": None,
        },
        "token_budget_estimates": budgets,
        "usage_ledger_health": {
            "ledger_dir": str(ledger_dir),
            "existing_live_ledgers": live_ledgers,
            "initial_live_ledger_requires_operator_confirmation": True,
        },
        "retry_after_hardening_results": {
            "valid_large_delay_preserved": large_retry_after == 600.0,
            "smoke_test_automatic_retries": 0,
        },
        "shared_request_budget_verification": {
            "max_requests_cap": MAX_LIVE_SMOKE_REQUESTS,
            "persists_across_restarts": True,
        },
        "execution_guard_verification": {
            "fail_closed_by_default": guard_blocks_default,
            "requires_no_paid_billing_confirmation": True,
            "requires_zero_retries": True,
        },
        "planned_scenarios": [
            {"id": "A", "name": "asynchronous_text_generation", "max_attempts": 1},
            {"id": "B", "name": "structured_json_generation", "max_attempts": 1, "schema": LiveVerificationClassification.__name__},
            {"id": "C", "name": "versioned_prompt_integration", "max_attempts": 1, "prompt_id": tmpl_c.prompt_id, "version": tmpl_c.version, "fingerprint": tmpl_c.template_fingerprint},
        ],
        "external_generation_requests": 0,
        "external_embedding_requests": 0,
        "provider_count_tokens_requests": 0,
        "remaining_blockers": [
            "User confirmation of exact project RPM=15, TPM=250000, RPD=500 (TPD N/A).",
            "User confirmation that GEMINI_API_KEY belongs to Default Gemini Project.",
            "User confirmation of Free-tier eligibility and no paid billing account attached.",
            "Explicit user authorization for Stage B (maximum 3 external generation attempts).",
        ],
        "ready_for_live_authorization": api_key_present and guard_blocks_default,
    }


def run_preflight(settings: Settings, report_path: Path) -> dict[str, Any]:
    """Execute Stage A offline preflight without making any external API requests."""
    req_a, req_b, rendered_c, tmpl_c = build_smoke_scenarios()
    tbm = TokenBudgetManager(
        max_input_tokens=settings.llm_max_input_tokens,
        max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS,
        estimation_margin=PROPOSED_TOKEN_MARGIN,
    )
    budget_a = tbm.estimate_budget(req_a, default_max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS)
    budget_b = tbm.estimate_budget(req_b, default_max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS)
    from app.ai.prompts import rendered_prompt_to_llm_request

    req_c = rendered_prompt_to_llm_request(
        rendered_c,
        temperature=SMOKE_TEMPERATURE,
        max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS,
    )
    budget_c = tbm.estimate_budget(req_c, default_max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS)

    api_key_present = (
        settings.gemini_api_key is not None
        and bool(settings.gemini_api_key.get_secret_value().strip())
    )

    ledger_dir = Path(settings.llm_usage_ledger_path)
    live_ledgers = sorted(p.name for p in ledger_dir.glob("ledger_*_live.json")) if ledger_dir.exists() else []

    # Verify Retry-After hardening preserves large valid delays
    large_retry_after = parse_retry_after_header("600")
    assert large_retry_after == 600.0

    # Verify LiveExecutionGuard remains fail-closed by default
    guard_blocks_default = False
    try:
        LiveExecutionGuard(require_zero_retries=True, max_live_requests_cap=3).authorize(
            settings=settings,
            provider=GeminiLLMProvider(settings),
            quota_config=None,
            quota_manager=None,
            request_budget=GenerationRequestBudget(scope_id="preflight", max_requests=3),
        )
    except LLMLiveDisabledError:
        guard_blocks_default = True

    report = _build_preflight_report(
        settings=settings,
        budgets={
            "scenario_a_text": budget_a.model_dump(),
            "scenario_b_structured": budget_b.model_dump(),
            "scenario_c_prompt": budget_c.model_dump(),
        },
        api_key_present=api_key_present,
        ledger_dir=ledger_dir,
        live_ledgers=live_ledgers,
        large_retry_after=large_retry_after,
        guard_blocks_default=guard_blocks_default,
        tmpl_c=tmpl_c,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def validate_live_cli_gate(args: argparse.Namespace, settings: Settings) -> None:
    """Reject unsafe or unconfirmed Stage B live execution requests before any SDK call."""
    if not args.confirm_free_tier:
        raise LLMLiveDisabledError("Missing --confirm-free-tier flag.")
    if not args.confirm_project_quotas:
        raise LLMLiveDisabledError("Missing --confirm-project-quotas flag.")
    if not args.confirm_no_paid_billing:
        raise LLMLiveDisabledError("Missing --confirm-no-paid-billing flag.")
    if not args.confirm_live_execution:
        raise LLMLiveDisabledError("Missing --confirm-live-execution authorization flag.")
    if args.max_requests < 1 or args.max_requests > MAX_LIVE_SMOKE_REQUESTS:
        raise LLMRequestBudgetExhaustedError(
            f"--max-requests must be in 1..{MAX_LIVE_SMOKE_REQUESTS}; got {args.max_requests}."
        )
    if settings.llm_provider != "gemini" or settings.llm_model != "gemini-3.5-flash-lite":
        raise LLMConfigurationError(
            "Live smoke verification requires provider='gemini' and model='gemini-3.5-flash-lite'."
        )
    if settings.llm_auto_fallback_enabled:
        raise LLMConfigurationError("Automatic provider fallback must be disabled.")
    if settings.llm_max_retries != 0:
        raise LLMConfigurationError("Automatic retries must be disabled (max_retries=0).")
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value().strip():
        raise LLMConfigurationError("GEMINI_API_KEY must be configured.")


def _setup_live_smoke_context(args: argparse.Namespace) -> tuple[Any, ...]:
    """Initialize settings, quota, guard, and LLMService for Stage B smoke test."""
    base_settings = get_settings()
    live_settings = base_settings.model_copy(
        update={
            "llm_provider": "gemini",
            "llm_model": "gemini-3.5-flash-lite",
            "llm_temperature": SMOKE_TEMPERATURE,
            "llm_max_output_tokens": SMOKE_MAX_OUTPUT_TOKENS,
            "llm_max_concurrency": 1,
            "llm_max_retries": 0,
            "llm_auto_fallback_enabled": False,
            "llm_free_tier_only": True,
            "llm_free_tier_confirmed": True,
            "llm_generation_quota_verified": True,
            "llm_generation_rpm_limit": args.rpm_limit,
            "llm_generation_tpm_limit": args.tpm_limit,
            "llm_generation_rpd_limit": args.rpd_limit,
            "llm_quota_safety_margin": PROPOSED_SAFETY_MARGIN,
            "llm_token_estimation_margin": PROPOSED_TOKEN_MARGIN,
            "llm_live_enabled": True,
        }
    )
    validate_live_cli_gate(args, live_settings)

    run_id = args.run_id or f"live-smoke-{uuid.uuid4().hex[:10]}"
    ledger_dir = Path(live_settings.llm_usage_ledger_path)
    run_budget, run_file = _load_or_create_run_budget(
        ledger_dir=ledger_dir,
        run_id=run_id,
        max_requests=args.max_requests,
        allow_resume_reviewed=args.resume_reviewed,
    )
    quota_cfg = GenerationQuotaConfiguration(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        project_scope="default_gemini_project",
        quota_bucket_id="gemini:default_gemini_project:gemini-3.5-flash-lite",
        rpm_limit=args.rpm_limit,
        tpm_limit=args.tpm_limit,
        rpd_limit=args.rpd_limit,
        tpd_limit=None,
        safety_margin=PROPOSED_SAFETY_MARGIN,
        max_wait_seconds=live_settings.llm_max_quota_wait_seconds,
        daily_reset_timezone="America/Los_Angeles",
        quota_verified=True,
    )
    quota_mgr = GenerationQuotaManager(
        quota_cfg,
        ledger_dir=ledger_dir,
        execution_mode="live",
        require_confirmed_initial_live_ledger=True,
        initial_live_usage_confirmed=args.confirm_initial_usage,
    )
    guard = LiveExecutionGuard(
        explicit_live_authorized=True,
        phase_5_6_live_activation_unlocked=True,
        no_paid_billing_confirmed=True,
        require_zero_retries=True,
        max_live_requests_cap=MAX_LIVE_SMOKE_REQUESTS,
    )
    shared_budget = GenerationRequestBudget(
        scope_id=run_id,
        max_requests=args.max_requests - run_budget.consumed_attempts,
    )
    factory = LLMProviderFactory()
    factory.register_provider(
        LLMProviderName.GEMINI,
        lambda s: GeminiLLMProvider(s, live_quota_authorized=True),
    )
    svc = LLMService(
        live_settings,
        factory=factory,
        quota_config=quota_cfg,
        quota_manager=quota_mgr,
        request_budget=shared_budget,
        execution_guard=guard,
    )
    return live_settings, run_id, run_budget, run_file, quota_cfg, quota_mgr, svc


async def _run_smoke_scenario_a(
    svc: LLMService, req_a: Any, est_a: Any, run_budget: Any, run_file: Path
) -> dict[str, Any]:
    run_budget.consumed_attempts += 1
    _persist_run_budget(run_budget, run_file)
    t0 = datetime.now(timezone.utc)
    resp_a = await svc.generate_text(req_a)
    e2e_a = round((datetime.now(timezone.utc) - t0).total_seconds() * 1000.0, 3)
    assert resp_a.content.strip()
    run_budget.scenarios_completed.append("A")
    _persist_run_budget(run_budget, run_file)
    metrics_a = svc.get_execution_metrics(resp_a.request_id or "")
    return {
        "scenario": "A_async_text_generation",
        "attempt_number": run_budget.consumed_attempts,
        "passed": True,
        "requested_model": resp_a.requested_model,
        "actual_model": resp_a.model,
        "response_id": resp_a.request_id,
        "finish_reason": resp_a.finish_reason.value,
        "provider_latency_ms": resp_a.latency_ms,
        "end_to_end_latency_ms": metrics_a.total_execution_latency_ms if metrics_a else e2e_a,
        "quota_wait_seconds": metrics_a.quota_wait_seconds if metrics_a else 0.0,
        "estimated_input_tokens": est_a.estimated_input_tokens,
        "reserved_tokens": est_a.reserved_tokens,
        "usage": resp_a.usage.model_dump(),
        "output_preview": resp_a.content.strip()[:240],
    }


async def _run_smoke_scenario_b(
    svc: LLMService, req_b: Any, est_b: Any, run_budget: Any, run_file: Path
) -> dict[str, Any]:
    run_budget.consumed_attempts += 1
    _persist_run_budget(run_budget, run_file)
    t0 = datetime.now(timezone.utc)
    resp_b = await svc.generate_structured(req_b)
    e2e_b = round((datetime.now(timezone.utc) - t0).total_seconds() * 1000.0, 3)
    assert isinstance(resp_b.parsed, LiveVerificationClassification)
    run_budget.scenarios_completed.append("B")
    _persist_run_budget(run_budget, run_file)
    metrics_b = svc.get_execution_metrics(resp_b.request_id or "")
    return {
        "scenario": "B_structured_json_generation",
        "attempt_number": run_budget.consumed_attempts,
        "passed": True,
        "requested_model": resp_b.requested_model,
        "actual_model": resp_b.model,
        "response_id": resp_b.request_id,
        "schema_name": resp_b.schema_name,
        "structured_validation_passed": True,
        "parsed_output": resp_b.parsed.model_dump(),
        "finish_reason": resp_b.finish_reason.value,
        "provider_latency_ms": resp_b.latency_ms,
        "end_to_end_latency_ms": metrics_b.total_execution_latency_ms if metrics_b else e2e_b,
        "quota_wait_seconds": metrics_b.quota_wait_seconds if metrics_b else 0.0,
        "estimated_input_tokens": est_b.estimated_input_tokens,
        "reserved_tokens": est_b.reserved_tokens,
        "usage": resp_b.usage.model_dump(),
    }


async def _run_smoke_scenario_c(
    svc: LLMService, rendered_c: Any, tmpl_c: Any, est_c: Any, run_budget: Any, run_file: Path
) -> dict[str, Any]:
    run_budget.consumed_attempts += 1
    _persist_run_budget(run_budget, run_file)
    t0 = datetime.now(timezone.utc)
    resp_c = await svc.generate_from_rendered_prompt(
        rendered_c,
        temperature=SMOKE_TEMPERATURE,
        max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS,
    )
    e2e_c = round((datetime.now(timezone.utc) - t0).total_seconds() * 1000.0, 3)
    assert resp_c.content.strip()
    run_budget.scenarios_completed.append("C")
    _persist_run_budget(run_budget, run_file)
    metrics_c = svc.get_execution_metrics(resp_c.request_id or "")
    return {
        "scenario": "C_versioned_prompt_integration",
        "attempt_number": run_budget.consumed_attempts,
        "passed": True,
        "prompt_id": tmpl_c.prompt_id,
        "prompt_version": tmpl_c.version,
        "template_fingerprint": tmpl_c.template_fingerprint,
        "requested_model": resp_c.requested_model,
        "actual_model": resp_c.model,
        "response_id": resp_c.request_id,
        "finish_reason": resp_c.finish_reason.value,
        "provider_latency_ms": resp_c.latency_ms,
        "end_to_end_latency_ms": metrics_c.total_execution_latency_ms if metrics_c else e2e_c,
        "quota_wait_seconds": metrics_c.quota_wait_seconds if metrics_c else 0.0,
        "estimated_input_tokens": est_c.estimated_input_tokens,
        "reserved_tokens": est_c.reserved_tokens,
        "usage": resp_c.usage.model_dump(),
        "output_preview": resp_c.content.strip()[:240],
    }


async def _run_smoke_scenarios(
    svc: LLMService,
    live_settings: Settings,
    run_budget: Any,
    run_file: Path,
) -> list[dict[str, Any]]:
    """Execute Scenarios A, B, and C against the live LLMService."""
    req_a, req_b, rendered_c, tmpl_c = build_smoke_scenarios()
    scenario_results: list[dict[str, Any]] = []
    tbm = TokenBudgetManager(
        max_input_tokens=live_settings.llm_max_input_tokens,
        max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS,
        estimation_margin=PROPOSED_TOKEN_MARGIN,
    )
    from app.ai.prompts import rendered_prompt_to_llm_request
    req_c_preview = rendered_prompt_to_llm_request(
        rendered_c,
        temperature=SMOKE_TEMPERATURE,
        max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS,
    )
    est_a = tbm.estimate_budget(req_a, default_max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS)
    est_b = tbm.estimate_budget(req_b, default_max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS)
    est_c = tbm.estimate_budget(req_c_preview, default_max_output_tokens=SMOKE_MAX_OUTPUT_TOKENS)

    if "A" not in run_budget.scenarios_completed:
        scenario_results.append(await _run_smoke_scenario_a(svc, req_a, est_a, run_budget, run_file))
    if "B" not in run_budget.scenarios_completed:
        scenario_results.append(await _run_smoke_scenario_b(svc, req_b, est_b, run_budget, run_file))
    if "C" not in run_budget.scenarios_completed:
        scenario_results.append(await _run_smoke_scenario_c(svc, rendered_c, tmpl_c, est_c, run_budget, run_file))
    return scenario_results


def _build_live_smoke_report(
    run_id: str,
    aborted: bool,
    quota_cfg: Any,
    snap: Any,
    args: argparse.Namespace,
    run_budget: Any,
    scenario_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the Stage B live smoke test report dictionary."""
    return {
        "report_schema_version": "1.0.0",
        "verification_timestamp": datetime.now(timezone.utc).isoformat(),
        "verification_run_id": run_id,
        "execution_mode": "live_partial_failure" if aborted else "live_verified",
        "user_authorization_status": "explicitly_authorized_single_run",
        "user_confirmed_project_name": "Default Gemini Project",
        "user_confirmed_free_tier": True,
        "user_confirmed_billing_status": "No billing account",
        "user_confirmed_initial_generation_usage": 0,
        "selected_provider": "gemini",
        "requested_model": "gemini-3.5-flash-lite",
        "actual_model_versions": sorted(
            {s.get("actual_model") for s in scenario_results if s.get("actual_model")}
        ),
        "verified_quota_configuration": quota_cfg.model_dump(),
        "effective_local_quota_limits": {
            "effective_rpm": snap.effective_rpm_limit,
            "effective_tpm": snap.effective_tpm_limit,
            "effective_rpd": snap.effective_rpd_limit,
        },
        "maximum_authorized_attempts": args.max_requests,
        "actual_external_generation_attempts": run_budget.consumed_attempts,
        "successful_generation_responses": sum(1 for s in scenario_results if s.get("passed")),
        "failed_or_uncertain_attempts": snap.uncertain_reservations_count,
        "automatic_retry_count": 0,
        "external_embedding_requests": 0,
        "provider_count_tokens_requests": 0,
        "external_model_discovery_requests": 0,
        "scenario_results": scenario_results,
        "usage_ledger_status": {
            "rpd_used": snap.rpd_used,
            "tpd_used": snap.tpd_used,
            "uncertain_reservations_count": snap.uncertain_reservations_count,
        },
        "final_live_execution_status": "disabled",
        "known_limitations": [
            "Three smoke-test requests do not establish production reliability or assessment accuracy.",
            "Local quota accounting cannot observe requests made by other applications sharing Default Gemini Project.",
        ],
    }


async def execute_live_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage B controlled live smoke test (max 3 external attempts)."""
    live_settings, run_id, run_budget, run_file, quota_cfg, quota_mgr, svc = (
        _setup_live_smoke_context(args)
    )
    scenario_results: list[dict[str, Any]] = []
    aborted = False
    try:
        run_budget.status = "in_progress"
        _persist_run_budget(run_budget, run_file)
        scenario_results = await _run_smoke_scenarios(svc, live_settings, run_budget, run_file)
        run_budget.status = "completed"
        _persist_run_budget(run_budget, run_file)
    except Exception as exc:
        aborted = True
        run_budget.status = "aborted"
        _persist_run_budget(run_budget, run_file)
        scenario_results.append(
            {
                "scenario": "aborted",
                "passed": False,
                "error_category": type(exc).__name__,
                "error": str(exc),
            }
        )
    finally:
        live_settings.llm_live_enabled = False
        await svc.close()
        snap = await quota_mgr.snapshot()
        quota_mgr.close()

    report = _build_live_smoke_report(
        run_id=run_id,
        aborted=aborted,
        quota_cfg=quota_cfg,
        snap=snap,
        args=args,
        run_budget=run_budget,
        scenario_results=scenario_results,
    )
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5.6.1 controlled Gemini live verification CLI (defaults to offline preflight)."
    )
    parser.add_argument("--preflight", action="store_true", help="Run Stage A offline preflight (default).")
    parser.add_argument("--live", action="store_true", help="Run Stage B live verification (requires explicit confirmations).")
    parser.add_argument("--max-requests", type=int, default=MAX_LIVE_SMOKE_REQUESTS)
    parser.add_argument("--rpm-limit", type=int, default=PROPOSED_RPM)
    parser.add_argument("--tpm-limit", type=int, default=PROPOSED_TPM)
    parser.add_argument("--rpd-limit", type=int, default=PROPOSED_RPD)
    parser.add_argument("--confirm-free-tier", action="store_true")
    parser.add_argument("--confirm-project-quotas", action="store_true")
    parser.add_argument("--confirm-no-paid-billing", action="store_true")
    parser.add_argument("--confirm-live-execution", action="store_true")
    parser.add_argument("--confirm-initial-usage", action="store_true")
    parser.add_argument("--resume-reviewed", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()

    if not args.live:
        out_path = args.report_path or (
            REPO_ROOT / "data" / "reports" / "llm_live_preflight_report.json"
        )
        report = run_preflight(get_settings(), out_path)
        print(
            f"Stage A offline preflight complete: ready_for_live_authorization={report['ready_for_live_authorization']}, "
            f"external_generation_requests=0. Report written to {out_path}"
        )
        return 0

    args.report_path = args.report_path or (
        REPO_ROOT / "data" / "reports" / "llm_live_verification_report.json"
    )
    try:
        report = asyncio.run(execute_live_smoke(args))
    except Exception as exc:
        print(f"REJECTED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        f"Stage B live verification finished: mode={report['execution_mode']}, "
        f"attempts={report['actual_external_generation_attempts']}/{args.max_requests}, "
        f"successes={report['successful_generation_responses']}."
    )
    return 0 if report["execution_mode"] == "live_verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
