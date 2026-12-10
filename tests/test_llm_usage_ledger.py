"""Automated tests for GenerationUsageLedger (Task 26 part 1)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.ai.llm import GenerationUsageLedger, LLMUsageLedgerError
from app.schemas.llm_quota import QuotaReservation, QuotaReservationStatus, UsageReconciliation


def test_usage_ledger_atomic_restart_recovery_and_interrupted_reservations(
    tmp_path: Path,
) -> None:
    ledger = GenerationUsageLedger(
        ledger_dir=tmp_path,
        provider="gemini",
        model="gemini-3.5-flash-lite",
        quota_bucket_id="gemini:default:gemini-3.5-flash-lite",
        execution_mode="offline_mocked",
        daily_window_date="2026-12-08",
    )
    res = QuotaReservation(
        reservation_id="qres-interrupted",
        request_id="req-1",
        provider="gemini",
        model="gemini-3.5-flash-lite",
        quota_bucket_id="gemini:default:gemini-3.5-flash-lite",
        execution_mode="offline_mocked",
        estimated_tokens=120,
        request_units=1,
        reserved_at_monotonic=1.0,
        reserved_at_utc="2026-12-08T10:00:00+00:00",
        status=QuotaReservationStatus.DISPATCHED,
    )
    ledger.record_reservation(res, "2026-12-08T10:00:00+00:00")
    ledger.close()

    # Restart recovery converts unfinished DISPATCHED reservation to UNCERTAIN_CONSUMPTION
    recovered = GenerationUsageLedger(
        ledger_dir=tmp_path,
        provider="gemini",
        model="gemini-3.5-flash-lite",
        quota_bucket_id="gemini:default:gemini-3.5-flash-lite",
        execution_mode="offline_mocked",
        daily_window_date="2026-12-08",
    )
    try:
        assert recovered.state.consumed_requests == 1
        assert recovered.state.consumed_tokens == 120
        assert recovered.state.uncertain_reservations_count == 1
        assert len(recovered.state.active_reservations) == 0

        # Duplicate reconciliation prevented
        with pytest.raises(LLMUsageLedgerError, match="Duplicate"):
            recovered.record_reconciliation(
                res,
                UsageReconciliation(
                    reservation_id=res.reservation_id,
                    request_id=res.request_id,
                    final_status=QuotaReservationStatus.RECONCILED,
                    reserved_tokens=120,
                    accounted_tokens=100,
                    token_delta=-20,
                    request_units_consumed=1,
                    usage_reported_by_provider=True,
                ),
                "2026-12-08T10:01:00+00:00",
            )
    finally:
        recovered.close()


def test_usage_ledger_corrupted_missing_live_and_lock_protection(
    tmp_path: Path,
) -> None:
    ledger = GenerationUsageLedger(
        ledger_dir=tmp_path,
        provider="gemini",
        model="gemini-3.5-flash-lite",
        quota_bucket_id="gemini:corrupt:test",
        execution_mode="live",
        daily_window_date="2026-12-08",
    )
    ledger_path = ledger.ledger_file
    ledger.close()

    # Corrupted JSON must fail closed rather than resetting quota to 0
    ledger_path.write_text("{corrupted json", encoding="utf-8")
    with pytest.raises(LLMUsageLedgerError, match="corrupted"):
        GenerationUsageLedger(
            ledger_dir=tmp_path,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            quota_bucket_id="gemini:corrupt:test",
            execution_mode="live",
            daily_window_date="2026-12-08",
        )

    # Quarantine & verify missing expected live ledger fails closed
    quarantined = GenerationUsageLedger.quarantine_corrupted_ledger(ledger_path)
    assert quarantined.exists()
    with pytest.raises(LLMUsageLedgerError, match="missing"):
        GenerationUsageLedger(
            ledger_dir=tmp_path,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            quota_bucket_id="gemini:corrupt:test",
            execution_mode="live",
            daily_window_date="2026-12-08",
            expect_existing_live_ledger=True,
        )

    # Active PID lock blocks concurrent writer
    lock_file = tmp_path / "ledger_gemini_lock_test_offline_mocked.lock"
    lock_file.write_text(f"{os.getpid()}", encoding="ascii")
    with pytest.raises(LLMUsageLedgerError, match="locked"):
        GenerationUsageLedger(
            ledger_dir=tmp_path,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            quota_bucket_id="gemini:lock:test",
            execution_mode="offline_mocked",
            daily_window_date="2026-12-08",
        )
    lock_file.unlink(missing_ok=True)
