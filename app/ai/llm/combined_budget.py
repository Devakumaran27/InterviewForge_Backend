"""Persistent cross-process combined (embedding + generation) live request budget (Phase A.1.7)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if sys.platform == "win32":
    import msvcrt
else:  # pragma: no cover
    import fcntl


MAX_STAGE_B_EMBEDDING_ATTEMPTS = 5
MAX_STAGE_B_GENERATION_ATTEMPTS = 4
MAX_STAGE_B_COMBINED_ATTEMPTS = 9


class CombinedBudgetError(RuntimeError):
    """Fail-closed exception for persistent combined request budget violations."""


class LiveRAGAuthorizationPlan(BaseModel):
    """Strict typed authorization plan for future Stage B live RAG evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_version: str = Field(default="2.0.0", min_length=1)
    plan_id: str = Field(min_length=3, max_length=64)
    approved: bool = False
    approved_scenario_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    per_scenario_embedding_ceilings: dict[str, int]
    per_scenario_generation_ceilings: dict[str, int]
    approved_embedding_model: str = "gemini-embedding-001"
    approved_generation_model: str = "gemini-3.5-flash-lite"
    approved_prompt_versions: dict[str, str]
    max_embedding_attempts: int = Field(ge=1, le=MAX_STAGE_B_EMBEDDING_ATTEMPTS)
    max_generation_attempts: int = Field(ge=0, le=MAX_STAGE_B_GENERATION_ATTEMPTS)
    max_combined_attempts: int = Field(ge=1, le=MAX_STAGE_B_COMBINED_ATTEMPTS)
    max_retries: int = Field(default=0, ge=0, le=0)
    max_concurrency: int = Field(default=1, ge=1, le=1)
    embedding_rpm_limit: int = Field(gt=0)
    embedding_tpm_limit: int = Field(gt=0)
    embedding_rpd_limit: int = Field(gt=0)
    embedding_tpd_limit_status: Literal["confirmed_none", "confirmed_numeric", "unknown"] = "unknown"
    generation_rpm_limit: int = Field(gt=0)
    generation_tpm_limit: int = Field(gt=0)
    generation_rpd_limit: int = Field(gt=0)
    generation_tpd_limit_status: Literal["confirmed_none", "confirmed_numeric", "unknown"] = "unknown"
    confirmed_provider_day_usage: dict[str, int]
    confirmed_free_tier: bool
    confirmed_no_paid_billing: bool
    confirmed_api_key_project: str = Field(min_length=1, max_length=120)
    confirmed_data_transmission: bool
    approved_scenario_fingerprint: str = Field(min_length=64, max_length=64)
    authorization_expiration: datetime

    @model_validator(mode="after")
    def _validate_ceilings(self) -> "LiveRAGAuthorizationPlan":
        if self.max_combined_attempts > MAX_STAGE_B_COMBINED_ATTEMPTS:
            raise ValueError("max_combined_attempts exceeds 9.")
        if self.max_embedding_attempts + self.max_generation_attempts > MAX_STAGE_B_COMBINED_ATTEMPTS:
            raise ValueError("Combined embedding + generation ceiling exceeds 9.")
        if "Scenario-E" in self.per_scenario_generation_ceilings and self.per_scenario_generation_ceilings["Scenario-E"] != 0:
            raise ValueError("Scenario-E generation ceiling must be 0.")
        if not (self.confirmed_free_tier and self.confirmed_no_paid_billing and self.confirmed_data_transmission):
            raise ValueError("Free-tier, no-paid-billing, and data-transmission confirmations are mandatory.")
        if self.embedding_tpd_limit_status == "unknown" or self.generation_tpd_limit_status == "unknown":
            raise ValueError("Embedding and generation TPD limit status must be confirmed.")
        return self

    def compute_fingerprint(self) -> str:
        payload = self.model_dump(mode="json", exclude={"approved"})
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


class BudgetReservationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reservation_id: str
    scenario_id: str
    request_type: Literal["embedding", "generation"]
    model: str
    state: Literal["reserved", "dispatch_started", "succeeded", "failed", "uncertain"]
    created_at_utc: str
    updated_at_utc: str


class PersistedCombinedBudgetState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    plan_id: str
    plan_fingerprint: str
    max_embedding_attempts: int
    max_generation_attempts: int
    max_combined_attempts: int
    embedding_attempts_used: int = 0
    generation_attempts_used: int = 0
    combined_attempts_used: int = 0
    per_scenario_embedding_used: dict[str, int] = Field(default_factory=dict)
    per_scenario_generation_used: dict[str, int] = Field(default_factory=dict)
    reservations: dict[str, BudgetReservationRecord] = Field(default_factory=dict)
    run_status: Literal["active", "exhausted", "halted"] = "active"


@contextlib.contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        if sys.platform == "win32":
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:  # pragma: no cover
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class PersistedCombinedRequestBudget:
    """Atomic, cross-process persistent combined budget enforcing 5 embedding + 4 generation = 9."""

    def __init__(self, ledger_path: Path) -> None:
        self._ledger_path = ledger_path
        self._lock_path = ledger_path.with_suffix(ledger_path.suffix + ".lock")

    @staticmethod
    def initialize_run(
        ledger_path: Path,
        *,
        run_id: str,
        plan: LiveRAGAuthorizationPlan,
    ) -> PersistedCombinedRequestBudget:
        if not plan.approved:
            raise CombinedBudgetError("Authorization plan is not approved.")
        if plan.authorization_expiration <= datetime.now(timezone.utc):
            raise CombinedBudgetError("Authorization plan is expired.")

        inst = PersistedCombinedRequestBudget(ledger_path)
        with _file_lock(inst._lock_path):
            if ledger_path.exists():
                existing = inst._read_state_locked()
                if existing.run_id == run_id:
                    raise CombinedBudgetError(f"Duplicate run_id '{run_id}'.")
            state = PersistedCombinedBudgetState(
                run_id=run_id,
                plan_id=plan.plan_id,
                plan_fingerprint=plan.compute_fingerprint(),
                max_embedding_attempts=plan.max_embedding_attempts,
                max_generation_attempts=plan.max_generation_attempts,
                max_combined_attempts=plan.max_combined_attempts,
            )
            inst._write_state_locked(state)
        return inst

    def _read_state_locked(self) -> PersistedCombinedBudgetState:
        if not self._ledger_path.exists():
            raise CombinedBudgetError("Persistent combined budget ledger is missing (fail-closed).")
        try:
            raw = json.loads(self._ledger_path.read_text(encoding="utf-8"))
            return PersistedCombinedBudgetState.model_validate(raw)
        except Exception as exc:
            raise CombinedBudgetError(f"Corrupted persistent budget ledger: {type(exc).__name__}") from exc

    def _write_state_locked(self, state: PersistedCombinedBudgetState) -> None:
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._ledger_path.with_suffix(f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        tmp.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self._ledger_path)

    def reserve_attempt(
        self,
        *,
        plan: LiveRAGAuthorizationPlan,
        scenario_id: str,
        request_type: Literal["embedding", "generation"],
        model: str,
        is_retry: bool = False,
        is_repair: bool = False,
        is_cache_hit: bool = False,
    ) -> str | None:
        if is_retry or is_repair:
            raise CombinedBudgetError("Retry and repair requests are forbidden in Stage B.")
        if not plan.approved:
            raise CombinedBudgetError("Authorization plan is not approved.")
        if plan.authorization_expiration <= datetime.now(timezone.utc):
            raise CombinedBudgetError("Authorization plan has expired.")
        if scenario_id not in plan.approved_scenario_ids:
            raise CombinedBudgetError(f"Unauthorized scenario '{scenario_id}'.")

        expected_model = (
            plan.approved_embedding_model if request_type == "embedding" else plan.approved_generation_model
        )
        if model != expected_model:
            raise CombinedBudgetError(f"Model mismatch: expected '{expected_model}', got '{model}'.")

        if request_type == "embedding" and is_cache_hit:
            return None  # Cache hit consumes zero external attempts

        now_iso = datetime.now(timezone.utc).isoformat()
        with _file_lock(self._lock_path):
            state = self._read_state_locked()
            if state.plan_fingerprint != plan.compute_fingerprint():
                raise CombinedBudgetError("Authorization plan fingerprint mismatch (fail-closed).")
            if state.run_status != "active":
                raise CombinedBudgetError(f"Run status is '{state.run_status}'; cannot reserve.")
            if state.combined_attempts_used >= state.max_combined_attempts:
                state.run_status = "exhausted"
                self._write_state_locked(state)
                raise CombinedBudgetError("Combined external request budget exhausted (max 9).")

            if request_type == "embedding":
                scen_cap = plan.per_scenario_embedding_ceilings.get(scenario_id, 0)
                scen_used = state.per_scenario_embedding_used.get(scenario_id, 0)
                if scen_used >= scen_cap:
                    raise CombinedBudgetError(f"Scenario '{scenario_id}' embedding ceiling reached.")
                if state.embedding_attempts_used >= state.max_embedding_attempts:
                    raise CombinedBudgetError("Embedding attempt ceiling reached (max 5).")
                state.embedding_attempts_used += 1
                state.per_scenario_embedding_used[scenario_id] = scen_used + 1
            else:
                scen_cap = plan.per_scenario_generation_ceilings.get(scenario_id, 0)
                scen_used = state.per_scenario_generation_used.get(scenario_id, 0)
                if scen_used >= scen_cap:
                    raise CombinedBudgetError(f"Scenario '{scenario_id}' generation ceiling reached.")
                if state.generation_attempts_used >= state.max_generation_attempts:
                    raise CombinedBudgetError("Generation attempt ceiling reached (max 4).")
                state.generation_attempts_used += 1
                state.per_scenario_generation_used[scenario_id] = scen_used + 1

            state.combined_attempts_used += 1
            res_id = f"res-{uuid.uuid4().hex[:12]}"
            state.reservations[res_id] = BudgetReservationRecord(
                reservation_id=res_id,
                scenario_id=scenario_id,
                request_type=request_type,
                model=model,
                state="reserved",
                created_at_utc=now_iso,
                updated_at_utc=now_iso,
            )
            self._write_state_locked(state)
            return res_id

    def transition(
        self,
        reservation_id: str,
        new_state: Literal["dispatch_started", "succeeded", "failed", "uncertain"],
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with _file_lock(self._lock_path):
            state = self._read_state_locked()
            rec = state.reservations.get(reservation_id)
            if rec is None:
                raise CombinedBudgetError(f"Unknown reservation_id '{reservation_id}'.")
            rec.state = new_state
            rec.updated_at_utc = now_iso
            self._write_state_locked(state)

    def snapshot(self) -> PersistedCombinedBudgetState:
        with _file_lock(self._lock_path):
            return self._read_state_locked()


class PersistedConsumedAuthorizationRegistry:
    """Single-use authorization registry keyed by draft/plan fingerprint (prevents replay)."""

    def __init__(self, registry_path: Path) -> None:
        self._path = registry_path
        self._lock_path = registry_path.with_suffix(registry_path.suffix + ".lock")

    def claim_once(self, *, auth_fingerprint: str, run_id: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with _file_lock(self._lock_path):
            data: dict[str, dict[str, str]] = {}
            if self._path.exists():
                try:
                    data = json.loads(self._path.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise CombinedBudgetError(
                        f"Corrupted consumed authorization registry: {type(exc).__name__}"
                    ) from exc
            if auth_fingerprint in data:
                prev = data[auth_fingerprint].get("run_id", "unknown")
                raise CombinedBudgetError(
                    f"Authorization fingerprint already consumed by run '{prev}' (replay rejected)."
                )
            data[auth_fingerprint] = {"run_id": run_id, "claimed_at_utc": now_iso}
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self._path)
