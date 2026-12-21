"""Typed Pydantic schemas for generation token budgets, quotas, retries, and telemetry."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QuotaReservationStatus(StrEnum):
    """Lifecycle states of an atomic generation quota reservation."""

    RESERVED = "reserved"
    DISPATCHED = "dispatched"
    RECONCILED = "reconciled"
    RELEASED = "released"
    UNCERTAIN_CONSUMPTION = "uncertain_consumption"


class GenerationQuotaConfiguration(BaseModel):
    """Validated generation quota configuration (separate from embedding quotas)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    project_scope: str = Field(default="default", min_length=1)
    quota_bucket_id: str = Field(..., min_length=1)
    rpm_limit: int | None = Field(default=None, ge=1)
    tpm_limit: int | None = Field(default=None, ge=1)
    rpd_limit: int | None = Field(default=None, ge=1)
    tpd_limit: int | None = Field(default=None, ge=1)
    safety_margin: float = Field(default=0.20, ge=0.0, lt=1.0)
    max_wait_seconds: float = Field(default=30.0, ge=0.0, le=300.0)
    daily_reset_timezone: str = Field(default="America/Los_Angeles", min_length=1)
    quota_verified: bool = False

    @field_validator("daily_reset_timezone")
    @classmethod
    def validate_daily_reset_timezone(cls, value: str) -> str:
        """Validate daily_reset_timezone is a valid IANA timezone."""
        tz_name = value.strip()
        if not tz_name:
            raise ValueError("daily_reset_timezone must not be blank.")
        try:
            ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid daily_reset_timezone: {tz_name!r}") from exc
        return tz_name


class GenerationQuotaSnapshot(BaseModel):
    """Point-in-time snapshot of generation quota consumption and effective limits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model: str
    quota_bucket_id: str
    execution_mode: Literal["offline_mocked", "live"]
    daily_window_date: str
    rpm_used: int = Field(..., ge=0)
    rpm_limit: int | None = None
    effective_rpm_limit: int | None = None
    tpm_used: int = Field(..., ge=0)
    tpm_limit: int | None = None
    effective_tpm_limit: int | None = None
    rpd_used: int = Field(..., ge=0)
    rpd_limit: int | None = None
    effective_rpd_limit: int | None = None
    tpd_used: int = Field(..., ge=0)
    tpd_limit: int | None = None
    effective_tpd_limit: int | None = None
    total_wait_seconds: float = Field(..., ge=0.0)
    uncertain_reservations_count: int = Field(default=0, ge=0)


class TokenBudget(BaseModel):
    """Heuristic input/output token budget computed before provider dispatch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    estimated_system_tokens: int = Field(..., ge=0)
    estimated_messages_tokens: int = Field(..., ge=0)
    estimated_schema_tokens: int = Field(..., ge=0)
    estimated_overhead_tokens: int = Field(..., ge=0)
    estimated_input_tokens: int = Field(..., ge=0)
    max_output_tokens: int = Field(..., ge=1)
    reserved_tokens: int = Field(..., ge=1)
    estimation_margin: float = Field(..., ge=0.0, lt=1.0)
    estimation_method: str
    accounting_policy: str
    is_exact_api_count: bool = False


class QuotaReservation(BaseModel):
    """Atomic quota reservation created before a potentially external attempt."""

    model_config = ConfigDict(extra="forbid")

    reservation_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1)
    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    quota_bucket_id: str = Field(..., min_length=1)
    execution_mode: Literal["offline_mocked", "live"]
    estimated_tokens: int = Field(..., ge=1)
    request_units: int = Field(default=1, ge=1)
    reserved_at_monotonic: float = Field(..., ge=0.0)
    reserved_at_utc: str = Field(..., min_length=1)
    status: QuotaReservationStatus = QuotaReservationStatus.RESERVED
    wait_seconds: float = Field(default=0.0, ge=0.0)


class UsageReconciliation(BaseModel):
    """Outcome of reconciling an atomic reservation with provider-reported usage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reservation_id: str
    request_id: str
    final_status: QuotaReservationStatus
    reserved_tokens: int = Field(..., ge=0)
    actual_input_tokens: int | None = Field(default=None, ge=0)
    actual_output_tokens: int | None = Field(default=None, ge=0)
    actual_total_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    accounted_tokens: int = Field(..., ge=0)
    token_delta: int
    request_units_consumed: int = Field(..., ge=0)
    usage_reported_by_provider: bool


class GenerationUsageRecord(BaseModel):
    """Sanitized persistent ledger entry for a generation attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str
    request_id: str
    provider: str
    model: str
    quota_bucket_id: str
    execution_mode: Literal["offline_mocked", "live"]
    status: QuotaReservationStatus
    reserved_tokens: int = Field(..., ge=0)
    actual_total_tokens: int | None = Field(default=None, ge=0)
    accounted_tokens: int = Field(..., ge=0)
    request_units: int = Field(..., ge=0)
    daily_window_date: str
    recorded_at_utc: str


class GenerationRequestBudget(BaseModel):
    """Execution-scope external request cap (tracks real vs mocked calls separately)."""

    model_config = ConfigDict(extra="forbid")

    scope_id: str = Field(..., min_length=1)
    max_requests: int = Field(..., ge=0)
    consumed_external_requests: int = Field(default=0, ge=0)
    mocked_invocations: int = Field(default=0, ge=0)

    @property
    def remaining_requests(self) -> int:
        return max(0, self.max_requests - self.consumed_external_requests)


class RetryConfiguration(BaseModel):
    """Validated bounded retry configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_retries: int = Field(default=2, ge=0, le=10)
    initial_delay_seconds: float = Field(default=2.0, gt=0.0, le=60.0)
    max_delay_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    jitter_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    total_execution_timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)


class RetryAttempt(BaseModel):
    """Telemetry for a single generation attempt inside RetryManager."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attempt_number: int = Field(..., ge=1)
    started_at_monotonic: float = Field(..., ge=0.0)
    delay_before_seconds: float = Field(default=0.0, ge=0.0)
    retry_after_seconds: float | None = Field(default=None, ge=0.0)
    succeeded: bool
    error_category: str | None = None
    retryable: bool = False


class RetryExecutionResult(BaseModel):
    """Summary of bounded retry orchestration for a single request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    succeeded: bool
    attempts_used: int = Field(..., ge=1)
    retries_performed: int = Field(..., ge=0)
    total_wait_seconds: float = Field(..., ge=0.0)
    total_elapsed_ms: float = Field(..., ge=0.0)
    attempts: tuple[RetryAttempt, ...]


class LiveExecutionAuthorization(BaseModel):
    """Result of LiveExecutionGuard evaluation before any real external call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    authorized: bool
    execution_mode: Literal["offline_mocked", "live"]
    provider: str
    model: str
    reason: str
    checks_passed: tuple[str, ...] = ()


class GenerationExecutionMetrics(BaseModel):
    """Request-scoped, secret-safe operational telemetry for a single execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    provider: str
    model: str
    purpose: str
    execution_mode: Literal["offline_mocked", "live"]
    schema_name: str | None = None
    validation_success: bool | None = None
    estimated_input_tokens: int = Field(default=0, ge=0)
    reserved_tokens: int = Field(default=0, ge=0)
    actual_input_tokens: int | None = Field(default=None, ge=0)
    actual_output_tokens: int | None = Field(default=None, ge=0)
    actual_total_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    quota_wait_seconds: float = Field(default=0.0, ge=0.0)
    provider_latency_ms: float | None = Field(default=None, ge=0.0)
    total_execution_latency_ms: float = Field(default=0.0, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    request_budget_consumed: int = Field(default=0, ge=0)
    finish_reason: str | None = None
    error_category: str | None = None
    final_status: str
