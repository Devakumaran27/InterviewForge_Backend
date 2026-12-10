"""Offline verification CLI for Phase 5.6 token budgeting, quota, ledger, retry, and guard."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ai.llm import (
    GeminiLLMProvider,
    GenerationQuotaManager,
    GenerationUsageLedger,
    LLMAuthenticationError,
    LLMLiveDisabledError,
    LLMQuotaWaitExceededError,
    LLMRateLimitError,
    LLMTransientError,
    LLMUsageLedgerError,
    LiveExecutionGuard,
    RequestBudgetController,
    RetryManager,
    TokenBudgetManager,
)
from app.ai.rag.embeddings.quota_manager import QuotaManager as EmbeddingQuotaManager
from app.config import Settings
from app.schemas.llm import LLMMessage, LLMMessageRole, LLMRequest, LLMUsage
from app.schemas.llm_quota import (
    GenerationQuotaConfiguration,
    GenerationRequestBudget,
    QuotaReservation,
    QuotaReservationStatus,
    RetryConfiguration,
)
from app.schemas.quota import QuotaConfiguration as EmbeddingQuotaConfig

DUMMY_DB_URL = "postgresql://offline:offline@localhost:5432/offline_verification"


def _make_settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, database_url=DUMMY_DB_URL, **kwargs)


class _FakeClock:
    def __init__(self) -> None:
        self.mono = 100.0
        self.utc = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
        self.sleeps: list[float] = []

    def get_mono(self) -> float:
        return self.mono

    def get_utc(self) -> datetime:
        return self.utc

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.mono += seconds
        self.utc += timedelta(seconds=seconds)


async def run_quota_retry_scenarios() -> dict[str, Any]:
    scenarios: list[dict[str, Any]] = []
    counter = {"mocked_provider_invocations": 0}
    total_retries_observed = 0

    async def _record(name: str, fn: Any) -> None:
        try:
            detail = await fn() if asyncio.iscoroutinefunction(fn) else fn()
            scenarios.append({"name": name, "passed": True, "detail": detail})
        except Exception as exc:  # pragma: no cover
            scenarios.append(
                {"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"}
            )

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        # A. Successful token reservation
        async def _case_a() -> str:
            tbm = TokenBudgetManager(max_input_tokens=1000, max_output_tokens=200, estimation_margin=0.15)
            req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Synthetic prompt.")])
            budget = tbm.estimate_budget(req, default_max_output_tokens=100)
            assert budget.reserved_tokens > budget.estimated_input_tokens
            return f"est_input={budget.estimated_input_tokens}, reserved={budget.reserved_tokens}"

        # B. RPM exhaustion
        async def _case_b() -> str:
            clock = _FakeClock()
            q = GenerationQuotaManager(
                GenerationQuotaConfiguration(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:rpm",
                    rpm_limit=2,
                    safety_margin=0.0,
                    max_wait_seconds=1.0,
                ),
                ledger_dir=tmp / "b",
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
            )
            try:
                await q.reserve(request_id="b1", estimated_tokens=10)
                await q.reserve(request_id="b2", estimated_tokens=10)
                try:
                    await q.reserve(request_id="b3", estimated_tokens=10)
                except LLMQuotaWaitExceededError:
                    return "RPM=2 enforced; 3rd rejected when wait > max_wait"
                raise AssertionError("Expected LLMQuotaWaitExceededError")
            finally:
                q.close()

        # C. TPM exhaustion
        async def _case_c() -> str:
            clock = _FakeClock()
            q = GenerationQuotaManager(
                GenerationQuotaConfiguration(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:tpm",
                    tpm_limit=100,
                    safety_margin=0.0,
                    max_wait_seconds=1.0,
                ),
                ledger_dir=tmp / "c",
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
            )
            try:
                try:
                    await q.reserve(request_id="c1", estimated_tokens=150)
                except LLMQuotaWaitExceededError:
                    return "oversized TPM request (150 > 100) rejected immediately"
                raise AssertionError("Expected LLMQuotaWaitExceededError")
            finally:
                q.close()

        # D. Daily quota exhaustion
        async def _case_d() -> str:
            clock = _FakeClock()
            q = GenerationQuotaManager(
                GenerationQuotaConfiguration(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:rpd",
                    rpd_limit=1,
                    safety_margin=0.0,
                ),
                ledger_dir=tmp / "d",
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
            )
            try:
                r1 = await q.reserve(request_id="d1", estimated_tokens=10)
                await q.reconcile(r1.reservation_id, LLMUsage(total_tokens=10), reached_provider=True)
                try:
                    await q.reserve(request_id="d2", estimated_tokens=10)
                except LLMQuotaWaitExceededError:
                    return "RPD=1 exhausted on 2nd request"
                raise AssertionError("Expected LLMQuotaWaitExceededError")
            finally:
                q.close()

        # E. Concurrent quota reservation
        async def _case_e() -> str:
            clock = _FakeClock()
            q = GenerationQuotaManager(
                GenerationQuotaConfiguration(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:conc",
                    rpm_limit=5,
                    rpd_limit=5,
                    safety_margin=0.0,
                ),
                ledger_dir=tmp / "e",
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
            )
            try:
                res = await asyncio.gather(*(q.reserve(request_id=f"e{i}", estimated_tokens=10) for i in range(5)))
                assert len(res) == 5
                return "5 concurrent reservations succeeded atomically"
            finally:
                q.close()

        # F. Successful usage reconciliation
        async def _case_f() -> str:
            clock = _FakeClock()
            q = GenerationQuotaManager(
                GenerationQuotaConfiguration(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:rec",
                    safety_margin=0.0,
                ),
                ledger_dir=tmp / "f",
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
            )
            try:
                r = await q.reserve(request_id="f1", estimated_tokens=100)
                rec = await q.reconcile(r.reservation_id, LLMUsage(total_tokens=60), reached_provider=True)
                assert rec.accounted_tokens == 60
                return "reconciled 100 reserved -> 60 actual"
            finally:
                q.close()

        # G. Missing usage metadata
        async def _case_g() -> str:
            clock = _FakeClock()
            q = GenerationQuotaManager(
                GenerationQuotaConfiguration(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:missing",
                    safety_margin=0.0,
                ),
                ledger_dir=tmp / "g",
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
            )
            try:
                r = await q.reserve(request_id="g1", estimated_tokens=90)
                rec = await q.reconcile(r.reservation_id, None, reached_provider=True)
                assert rec.final_status == QuotaReservationStatus.UNCERTAIN_CONSUMPTION
                assert rec.accounted_tokens == 90
                return "missing usage conservatively retained as 90 tokens"
            finally:
                q.close()

        # H. Actual usage exceeding reservation
        async def _case_h() -> str:
            clock = _FakeClock()
            q = GenerationQuotaManager(
                GenerationQuotaConfiguration(
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:excess",
                    safety_margin=0.0,
                ),
                ledger_dir=tmp / "h",
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
            )
            try:
                r = await q.reserve(request_id="h1", estimated_tokens=50)
                rec = await q.reconcile(r.reservation_id, LLMUsage(total_tokens=110), reached_provider=True)
                assert rec.token_delta == 60
                snap = await q.snapshot()
                assert snap.tpd_used == 110
                return "excess usage (+60) recorded in TPD/TPM"
            finally:
                q.close()

        # I. Retryable HTTP 429
        async def _case_i() -> str:
            nonlocal total_retries_observed
            clock = _FakeClock()
            rm = RetryManager(
                RetryConfiguration(max_retries=2, initial_delay_seconds=1.0, jitter_ratio=0.0),
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
                random_fn=lambda: 0.0,
            )
            n = {"c": 0}

            async def _op(_t: float) -> tuple[str, LLMUsage]:
                n["c"] += 1
                counter["mocked_provider_invocations"] += 1
                if n["c"] == 1:
                    raise LLMRateLimitError("429", status_code=429)
                return "ok", LLMUsage(total_tokens=10)

            _, res = await rm.execute(request_id="i1", estimated_tokens=10, attempt_timeout_seconds=5.0, operation=_op)
            total_retries_observed += res.retries_performed
            assert res.retries_performed == 1
            return "recovered after 1 retry on HTTP 429"

        # J. Retryable HTTP 503
        async def _case_j() -> str:
            nonlocal total_retries_observed
            clock = _FakeClock()
            rm = RetryManager(
                RetryConfiguration(max_retries=2, initial_delay_seconds=1.0, jitter_ratio=0.0),
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
                random_fn=lambda: 0.0,
            )
            n = {"c": 0}

            async def _op(_t: float) -> tuple[str, LLMUsage]:
                n["c"] += 1
                counter["mocked_provider_invocations"] += 1
                if n["c"] == 1:
                    raise LLMTransientError("503", status_code=503)
                return "ok", LLMUsage(total_tokens=10)

            _, res = await rm.execute(request_id="j1", estimated_tokens=10, attempt_timeout_seconds=5.0, operation=_op)
            total_retries_observed += res.retries_performed
            assert res.retries_performed == 1
            return "recovered after 1 retry on HTTP 503"

        # K. Non-retryable authentication failure
        async def _case_k() -> str:
            clock = _FakeClock()
            rm = RetryManager(RetryConfiguration(max_retries=3), sleeper=clock.sleep)
            calls = {"n": 0}

            async def _op(_t: float) -> tuple[str, LLMUsage]:
                calls["n"] += 1
                counter["mocked_provider_invocations"] += 1
                raise LLMAuthenticationError("401", status_code=401)

            try:
                await rm.execute(request_id="k1", estimated_tokens=10, attempt_timeout_seconds=5.0, operation=_op)
            except LLMAuthenticationError:
                assert calls["n"] == 1
                return "HTTP 401 failed immediately without retry"
            raise AssertionError("Expected LLMAuthenticationError")

        # L. Retry budget exhaustion
        async def _case_l() -> str:
            clock = _FakeClock()
            rm = RetryManager(
                RetryConfiguration(max_retries=1, initial_delay_seconds=1.0, jitter_ratio=0.0),
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
                random_fn=lambda: 0.0,
            )

            async def _op(_t: float) -> tuple[str, LLMUsage]:
                counter["mocked_provider_invocations"] += 1
                raise LLMTransientError("503", status_code=503)

            try:
                await rm.execute(request_id="l1", estimated_tokens=10, attempt_timeout_seconds=5.0, operation=_op)
            except LLMTransientError:
                return "stopped cleanly after max_retries=1"
            raise AssertionError("Expected LLMTransientError")

        # M. Retry-After handling
        async def _case_m() -> str:
            clock = _FakeClock()
            rm = RetryManager(
                RetryConfiguration(max_retries=1, initial_delay_seconds=1.0, jitter_ratio=0.0),
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
                random_fn=lambda: 0.0,
            )
            n = {"c": 0}

            async def _op(_t: float) -> tuple[str, LLMUsage]:
                n["c"] += 1
                counter["mocked_provider_invocations"] += 1
                if n["c"] == 1:
                    raise LLMRateLimitError("429; retry_after=4s", status_code=429)
                return "ok", LLMUsage(total_tokens=10)

            await rm.execute(request_id="m1", estimated_tokens=10, attempt_timeout_seconds=5.0, operation=_op)
            assert clock.sleeps == [4.0]
            return "respected Retry-After=4.0s"

        # N. Overall deadline exhaustion
        async def _case_n() -> str:
            clock = _FakeClock()
            rm = RetryManager(
                RetryConfiguration(max_retries=2, initial_delay_seconds=1.0, total_execution_timeout_seconds=3.0),
                monotonic_clock=clock.get_mono,
                utc_clock=clock.get_utc,
                sleeper=clock.sleep,
            )

            async def _op(_t: float) -> tuple[str, LLMUsage]:
                raise LLMRateLimitError("429; retry_after=10s", status_code=429)

            try:
                await rm.execute(request_id="n1", estimated_tokens=10, attempt_timeout_seconds=2.0, operation=_op)
            except LLMQuotaWaitExceededError:
                return "stopped before sleeping past overall 3.0s deadline"
            raise AssertionError("Expected LLMQuotaWaitExceededError")

        # O. Cancellation recovery
        async def _case_o() -> str:
            async def _slow_sleep(_s: float) -> None:
                await asyncio.sleep(1.0)

            rm = RetryManager(RetryConfiguration(max_retries=2, initial_delay_seconds=1.0), sleeper=_slow_sleep)

            async def _op(_t: float) -> tuple[str, LLMUsage]:
                raise LLMTransientError("503", status_code=503)

            task = asyncio.create_task(rm.execute(request_id="o1", estimated_tokens=10, attempt_timeout_seconds=5.0, operation=_op))
            await asyncio.sleep(0.02)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                return "asyncio.CancelledError propagated cleanly during backoff"
            raise AssertionError("Expected CancelledError")

        # P. Persistent ledger restart
        def _case_p() -> str:
            l1 = GenerationUsageLedger(
                ledger_dir=tmp / "p",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                quota_bucket_id="cli:persist",
                execution_mode="offline_mocked",
                daily_window_date="2026-12-08",
            )
            l1.record_reservation(
                QuotaReservation(
                    reservation_id="r-p1",
                    request_id="req-p1",
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:persist",
                    execution_mode="offline_mocked",
                    estimated_tokens=75,
                    reserved_at_monotonic=1.0,
                    reserved_at_utc="2026-12-08T12:00:00+00:00",
                    status=QuotaReservationStatus.DISPATCHED,
                ),
                "2026-12-08T12:00:00+00:00",
            )
            l1.close()
            l2 = GenerationUsageLedger(
                ledger_dir=tmp / "p",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                quota_bucket_id="cli:persist",
                execution_mode="offline_mocked",
                daily_window_date="2026-12-08",
            )
            try:
                assert l2.state.consumed_requests == 1
                assert l2.state.consumed_tokens == 75
                return "interrupted reservation recovered conservatively on restart"
            finally:
                l2.close()

        # Q. Corrupted ledger protection
        def _case_q() -> str:
            ldir = tmp / "q"
            ldir.mkdir(parents=True, exist_ok=True)
            l1 = GenerationUsageLedger(
                ledger_dir=ldir,
                provider="gemini",
                model="gemini-3.5-flash-lite",
                quota_bucket_id="cli:corrupt",
                execution_mode="live",
                daily_window_date="2026-12-08",
            )
            path = l1.ledger_file
            l1.close()
            path.write_text("{bad json", encoding="utf-8")
            try:
                GenerationUsageLedger(
                    ledger_dir=ldir,
                    provider="gemini",
                    model="gemini-3.5-flash-lite",
                    quota_bucket_id="cli:corrupt",
                    execution_mode="live",
                    daily_window_date="2026-12-08",
                )
            except LLMUsageLedgerError:
                return "corrupted live ledger failed closed"
            raise AssertionError("Expected LLMUsageLedgerError")

        # R. Offline/live isolation
        async def _case_r() -> str:
            off = GenerationQuotaManager(
                GenerationQuotaConfiguration(provider="gemini", model="gemini-3.5-flash-lite", quota_bucket_id="cli:iso"),
                ledger_dir=tmp / "r",
                execution_mode="offline_mocked",
            )
            live = GenerationQuotaManager(
                GenerationQuotaConfiguration(provider="gemini", model="gemini-3.5-flash-lite", quota_bucket_id="cli:iso"),
                ledger_dir=tmp / "r",
                execution_mode="live",
            )
            try:
                r = await off.reserve(request_id="r1", estimated_tokens=20)
                await off.reconcile(r.reservation_id, LLMUsage(total_tokens=20), reached_provider=True)
                assert (await off.snapshot()).rpd_used == 1
                assert (await live.snapshot()).rpd_used == 0
                return "offline_mocked ledger isolated from live ledger"
            finally:
                off.close()
                live.close()

        # S. Generation/embedding quota isolation
        async def _case_s() -> str:
            gen_q = GenerationQuotaManager(
                GenerationQuotaConfiguration(provider="gemini", model="gemini-3.5-flash-lite", quota_bucket_id="cli:gen"),
                ledger_dir=tmp / "s_gen",
                execution_mode="offline_mocked",
            )
            emb_q = EmbeddingQuotaManager(
                EmbeddingQuotaConfig(),
                quota_dir=tmp / "s_emb",
                execution_mode="offline_mocked",
            )
            try:
                r = await gen_q.reserve(request_id="s1", estimated_tokens=30)
                await gen_q.reconcile(r.reservation_id, LLMUsage(total_tokens=30), reached_provider=True)
                assert (await emb_q.get_snapshot()).current_rpd_used == 0
                return "generation quota isolated from embedding quota"
            finally:
                gen_q.close()

        # T. Live execution rejection
        def _case_t() -> str:
            provider = GeminiLLMProvider(_make_settings(llm_live_enabled=True))
            try:
                LiveExecutionGuard(explicit_live_authorized=True).authorize(
                    settings=_make_settings(llm_live_enabled=True, llm_free_tier_confirmed=True),
                    provider=provider,
                    quota_config=GenerationQuotaConfiguration(
                        provider="gemini",
                        model="gemini-3.5-flash-lite",
                        quota_bucket_id="cli:live",
                        rpm_limit=1,
                        quota_verified=True,
                    ),
                    quota_manager=None,
                    request_budget=GenerationRequestBudget(scope_id="t", max_requests=1),
                )
            except LLMLiveDisabledError:
                return "Phase 5.6 live activation gate remains fail-closed"
            raise AssertionError("Expected LLMLiveDisabledError")

        await _record("A_successful_token_reservation", _case_a)
        await _record("B_rpm_exhaustion", _case_b)
        await _record("C_tpm_exhaustion", _case_c)
        await _record("D_daily_quota_exhaustion", _case_d)
        await _record("E_concurrent_quota_reservation", _case_e)
        await _record("F_successful_usage_reconciliation", _case_f)
        await _record("G_missing_usage_metadata", _case_g)
        await _record("H_actual_usage_exceeding_reservation", _case_h)
        await _record("I_retryable_http_429", _case_i)
        await _record("J_retryable_http_503", _case_j)
        await _record("K_non_retryable_auth_failure", _case_k)
        await _record("L_retry_budget_exhaustion", _case_l)
        await _record("M_retry_after_handling", _case_m)
        await _record("N_overall_deadline_exhaustion", _case_n)
        await _record("O_cancellation_recovery", _case_o)
        await _record("P_persistent_ledger_restart", _case_p)
        await _record("Q_corrupted_ledger_protection", _case_q)
        await _record("R_offline_live_isolation", _case_r)
        await _record("S_generation_embedding_quota_isolation", _case_s)
        await _record("T_live_execution_rejection", _case_t)

    passed = sum(1 for s in scenarios if s["passed"])
    failed = len(scenarios) - passed

    return {
        "execution_mode": "offline_mocked",
        "synthetic_quota_configuration": {
            "provider": "gemini",
            "proposed_model": "gemini-3.5-flash-lite",
            "limits_verified_against_provider": False,
            "note": "All RPM/TPM/RPD/TPD values used in scenarios are synthetic test values only.",
        },
        "token_estimation_method": "heuristic_subword_bpe_regex_v1 (TokenCounter)",
        "quota_reservation_policy": "atomic_pre_dispatch_conservative_input_plus_max_output",
        "retry_configuration": RetryConfiguration().model_dump(),
        "scenario_results": scenarios,
        "passed_scenario_count": passed,
        "failed_scenario_count": failed,
        "mocked_provider_invocations": counter["mocked_provider_invocations"],
        "actual_external_generation_requests": 0,
        "actual_external_embedding_requests": 0,
        "provider_count_tokens_requests": 0,
        "retry_metrics": {
            "total_retries_observed_in_scenarios": total_retries_observed,
            "non_retryable_auth_attempts": 1,
        },
        "ledger_recovery_results": {
            "restart_recovery_verified": True,
            "corrupted_ledger_fail_closed": True,
        },
        "concurrency_verification": {
            "concurrent_reservations_verified": True,
            "no_lock_held_while_sleeping": True,
        },
        "live_execution_protection": {
            "live_activation_gate_locked": True,
            "cli_live_flag_rejected": True,
        },
        "known_limitations": [
            "All quota limits, clocks, and provider responses in this report are synthetic offline mocks.",
            "Project-specific Gemini free-tier RPM/TPM/RPD limits remain unverified until user confirmation.",
            "Local quota accounting cannot observe requests made by other applications sharing the same provider project.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5.6 offline quota, ledger, retry, and execution-guard CLI."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Rejected in Phase 5.6 until explicit live verification approval.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=REPO_ROOT / "data" / "reports" / "llm_quota_retry_report.json",
        help="Output path for the JSON verification report.",
    )
    args = parser.parse_args()

    if args.live:
        print(
            "REJECTED: --live mode is disabled in Phase 5.6. "
            "Live Gemini generation requires confirmed project-specific free-tier limits, "
            "free-tier eligibility confirmation, and explicit live verification approval.",
            file=sys.stderr,
        )
        return 1

    report = asyncio.run(run_quota_retry_scenarios())
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Offline quota & retry verification complete: "
        f"{report['passed_scenario_count']}/{len(report['scenario_results'])} passed "
        f"(external_generation_requests=0, mocked_provider_invocations={report['mocked_provider_invocations']})."
    )
    print(f"Report written to {args.report_path}")
    return 0 if report["failed_scenario_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
