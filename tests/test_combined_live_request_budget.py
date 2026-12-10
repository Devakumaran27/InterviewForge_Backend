"""Phase A.1.7 & A.1.8: Combined 5+4=9 persistent budget & authorization tests."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.ai.llm.combined_budget import (
    CombinedBudgetError,
    LiveRAGAuthorizationPlan,
    PersistedCombinedRequestBudget,
)
from scripts.verify_rag_generation_live import main as preflight_main, validate_live_cli_request


def _make_plan(*, approved: bool = True, expired: bool = False) -> LiveRAGAuthorizationPlan:
    exp = (
        datetime.now(timezone.utc) - timedelta(minutes=5)
        if expired
        else datetime.now(timezone.utc) + timedelta(hours=1)
    )
    return LiveRAGAuthorizationPlan(
        plan_id="plan-test-1",
        approved=approved,
        approved_scenario_ids=("Scenario-A", "Scenario-B", "Scenario-C", "Scenario-D", "Scenario-E"),
        per_scenario_embedding_ceilings={"Scenario-A": 1, "Scenario-B": 1, "Scenario-C": 1, "Scenario-D": 1, "Scenario-E": 1},
        per_scenario_generation_ceilings={"Scenario-A": 1, "Scenario-B": 1, "Scenario-C": 1, "Scenario-D": 1, "Scenario-E": 0},
        approved_prompt_versions={"rag.candidate_question_context": "1.1.0"},
        max_embedding_attempts=5,
        max_generation_attempts=4,
        max_combined_attempts=9,
        max_retries=0,
        max_concurrency=1,
        embedding_rpm_limit=15,
        embedding_tpm_limit=250000,
        embedding_rpd_limit=500,
        embedding_tpd_limit_status="confirmed_none",
        generation_rpm_limit=15,
        generation_tpm_limit=250000,
        generation_rpd_limit=500,
        generation_tpd_limit_status="confirmed_none",
        confirmed_provider_day_usage={"embedding_requests": 0, "generation_requests": 0},
        confirmed_free_tier=True,
        confirmed_no_paid_billing=True,
        confirmed_api_key_project="Default Gemini Project",
        confirmed_data_transmission=True,
        approved_scenario_fingerprint="a" * 64,
        authorization_expiration=exp,
    )


def test_combined_budget_enforces_5_embedding_4_generation_9_combined_and_rejections(tmp_path: Path) -> None:
    ledger = tmp_path / "combined_budget.json"
    plan = _make_plan()
    budget = PersistedCombinedRequestBudget.initialize_run(ledger, run_id="run-1", plan=plan)

    # Cache hit consumes zero attempts
    assert budget.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001", is_cache_hit=True) is None
    assert budget.snapshot().embedding_attempts_used == 0

    # 5 embedding attempts across A..E allowed
    for sid in ("Scenario-A", "Scenario-B", "Scenario-C", "Scenario-D", "Scenario-E"):
        rid = budget.reserve_attempt(plan=plan, scenario_id=sid, request_type="embedding", model="gemini-embedding-001")
        assert rid is not None
        budget.transition(rid, "dispatch_started")
        budget.transition(rid, "succeeded")

    # 6th embedding attempt (duplicate scenario) rejected
    with pytest.raises(CombinedBudgetError):
        budget.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001")

    # Scenario E generation rejected before dispatch
    with pytest.raises(CombinedBudgetError, match="generation ceiling reached"):
        budget.reserve_attempt(plan=plan, scenario_id="Scenario-E", request_type="generation", model="gemini-3.5-flash-lite")

    # 4 generation attempts across A..D allowed -> total 9 combined
    for sid in ("Scenario-A", "Scenario-B", "Scenario-C", "Scenario-D"):
        rid = budget.reserve_attempt(plan=plan, scenario_id=sid, request_type="generation", model="gemini-3.5-flash-lite")
        assert rid is not None
        budget.transition(rid, "dispatch_started")
        budget.transition(rid, "succeeded")

    snap = budget.snapshot()
    assert snap.embedding_attempts_used == 5
    assert snap.generation_attempts_used == 4
    assert snap.combined_attempts_used == 9

    # 10th combined attempt rejected
    with pytest.raises(CombinedBudgetError, match="exhausted"):
        budget.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="generation", model="gemini-3.5-flash-lite")

    # Restart preserves exhausted state
    restarted = PersistedCombinedRequestBudget(ledger)
    with pytest.raises(CombinedBudgetError, match="exhausted"):
        restarted.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001")


def test_budget_fail_closed_on_missing_corrupt_uncertain_and_invalid_plans(tmp_path: Path) -> None:
    plan = _make_plan()

    # Missing ledger fails closed
    missing_budget = PersistedCombinedRequestBudget(tmp_path / "missing.json")
    with pytest.raises(CombinedBudgetError, match="missing"):
        missing_budget.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001")

    # Corrupted ledger fails closed
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    corrupt_budget = PersistedCombinedRequestBudget(corrupt_path)
    with pytest.raises(CombinedBudgetError, match="Corrupted"):
        corrupt_budget.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001")

    # Retry, repair, wrong model, unauthorized scenario, unapproved, expired, changed fingerprint
    ledger = tmp_path / "uncertain.json"
    b = PersistedCombinedRequestBudget.initialize_run(ledger, run_id="run-u", plan=plan)
    with pytest.raises(CombinedBudgetError, match="Retry"):
        b.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001", is_retry=True)
    with pytest.raises(CombinedBudgetError, match="repair"):
        b.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001", is_repair=True)
    with pytest.raises(CombinedBudgetError, match="Model mismatch"):
        b.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="generation", model="gemini-2.5-pro")
    with pytest.raises(CombinedBudgetError, match="Unauthorized scenario"):
        b.reserve_attempt(plan=plan, scenario_id="Scenario-Z", request_type="embedding", model="gemini-embedding-001")
    with pytest.raises(CombinedBudgetError, match="not approved"):
        PersistedCombinedRequestBudget.initialize_run(tmp_path / "unapp.json", run_id="r2", plan=_make_plan(approved=False))
    with pytest.raises(CombinedBudgetError, match="expired"):
        PersistedCombinedRequestBudget.initialize_run(tmp_path / "exp.json", run_id="r3", plan=_make_plan(expired=True))

    changed_plan = plan.model_copy(update={"confirmed_api_key_project": "Other Project"})
    with pytest.raises(CombinedBudgetError, match="fingerprint mismatch"):
        b.reserve_attempt(plan=changed_plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001")

    # Uncertain attempt stays consumed across restart
    rid = b.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001")
    assert rid is not None
    b.transition(rid, "dispatch_started")
    b.transition(rid, "uncertain")
    restarted = PersistedCombinedRequestBudget(ledger)
    assert restarted.snapshot().embedding_attempts_used == 1
    assert restarted.snapshot().reservations[rid].state == "uncertain"


def test_concurrent_reservations_prevent_oversubscription(tmp_path: Path) -> None:
    ledger = tmp_path / "race.json"
    plan = _make_plan()
    PersistedCombinedRequestBudget.initialize_run(ledger, run_id="run-race", plan=plan)

    def _try_reserve(_i: int) -> bool:
        b = PersistedCombinedRequestBudget(ledger)
        try:
            b.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001")
            return True
        except CombinedBudgetError:
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_try_reserve, range(6)))

    assert sum(1 for o in outcomes if o) == 1
    assert PersistedCombinedRequestBudget(ledger).snapshot().embedding_attempts_used == 1


def test_live_cli_validation_rejects_excessive_ceilings_and_unapproved_plans(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_combined_attempts"):
        validate_live_cli_request(
            authorization_plan_path=None,
            max_embedding_attempts=5,
            max_generation_attempts=4,
            max_combined_attempts=10,
            max_retries=0,
            concurrency=1,
            authorize_live_run=True,
        )
    assert preflight_main(["--live"]) == 2
    out = tmp_path / "pf_v2.json"
    assert preflight_main(["--preflight", "--report-path", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["proposed_budget"]["max_combined_attempts"] == 9
    assert rep["external_generation_requests"] == 0
