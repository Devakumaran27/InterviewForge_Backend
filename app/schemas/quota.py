from typing import Literal

from pydantic import BaseModel, Field

QuotaStatus = Literal["allowed", "wait_required", "budget_exceeded", "oversized_rejected"]
ReservationState = Literal["reserved", "committed", "released", "uncertain"]


class QuotaConfiguration(BaseModel):
    """Conservative application-level quota limits (distinct from official provider limits)."""

    provider: str = Field(default="gemini", min_length=1)
    model: str = Field(default="gemini-embedding-001", min_length=1)
    project_label: str = Field(default="default_free_tier", min_length=1)
    rpm_limit: int = Field(default=10, ge=1)
    tpm_limit: int = Field(default=10000, ge=1)
    rpd_limit: int = Field(default=100, ge=1)
    safety_margin: float = Field(default=0.20, ge=0.0, lt=1.0)
    max_wait_seconds: float = Field(default=120.0, ge=0.0)
    daily_reset_timezone: str = Field(default="America/Los_Angeles", min_length=1)

    @property
    def effective_rpm_limit(self) -> int:
        return max(1, int(self.rpm_limit * (1.0 - self.safety_margin)))

    @property
    def effective_tpm_limit(self) -> int:
        return max(1, int(self.tpm_limit * (1.0 - self.safety_margin)))

    @property
    def effective_rpd_limit(self) -> int:
        return max(1, int(self.rpd_limit * (1.0 - self.safety_margin)))


class QuotaReservation(BaseModel):
    """Tracks an individual pre-dispatch quota reservation."""

    reservation_id: str = Field(..., min_length=3)
    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    project_label: str = Field(..., min_length=1)
    reserved_requests: int = Field(..., ge=1)
    estimated_input_tokens: int = Field(..., ge=1)
    reserved_at_utc: str = Field(..., min_length=1)
    monotonic_ts: float = Field(..., ge=0.0)
    status: ReservationState = "reserved"


class QuotaUsage(BaseModel):
    """Persistent daily usage ledger (local application accounting only)."""

    provider: str = Field(default="gemini", min_length=1)
    model: str = Field(default="gemini-embedding-001", min_length=1)
    project_label: str = Field(default="default_free_tier", min_length=1)
    daily_window_date: str = Field(..., min_length=10)
    consumed_requests: int = Field(default=0, ge=0)
    estimated_tokens_consumed: int = Field(default=0, ge=0)
    provider_reported_tokens: int | None = None
    is_local_estimate_only: bool = True
    last_updated_utc: str = Field(..., min_length=1)


class QuotaSnapshot(BaseModel):
    """Point-in-time view of sliding-window and daily quota budgets."""

    provider: str
    model: str
    project_label: str
    effective_rpm_limit: int
    effective_tpm_limit: int
    effective_rpd_limit: int
    current_rpm_used: int
    current_tpm_used: int
    current_rpd_used: int
    remaining_rpm: int
    remaining_tpm: int
    remaining_rpd: int
    daily_window_date: str
    is_local_estimate_only: bool = True


class QuotaDecision(BaseModel):
    """Structured outcome of a quota reservation check."""

    status: QuotaStatus
    allowed: bool
    wait_seconds: float = Field(default=0.0, ge=0.0)
    reason: str = Field(..., min_length=1)
    snapshot: QuotaSnapshot
    reservation: QuotaReservation | None = None
