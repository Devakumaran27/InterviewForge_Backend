"""Phase B.3: Cross-process subprocess locking, crash recovery, and replay prevention tests."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.ai.llm.combined_budget import (
    CombinedBudgetError,
    LiveRAGAuthorizationPlan,
    PersistedCombinedRequestBudget,
)


def _plan(plan_id: str = "stage-b-plan-1") -> LiveRAGAuthorizationPlan:
    return LiveRAGAuthorizationPlan(
        plan_id=plan_id,
        approved=True,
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
        authorization_expiration=datetime.now(timezone.utc) + timedelta(hours=1),
    )


def test_cross_process_subprocess_locking_prevents_oversubscription(tmp_path: Path) -> None:
    ledger = tmp_path / "cross_proc_budget.json"
    plan = _plan()
    PersistedCombinedRequestBudget.initialize_run(ledger, run_id="run-xp", plan=plan)

    plan_path = tmp_path / "plan.json"
    plan_path.write_text(plan.model_dump_json(), encoding="utf-8")

    worker_code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from app.ai.llm.combined_budget import CombinedBudgetError, LiveRAGAuthorizationPlan, PersistedCombinedRequestBudget\n"
        "ledger = Path(sys.argv[1])\n"
        "plan = LiveRAGAuthorizationPlan.model_validate(json.loads(Path(sys.argv[2]).read_text(encoding='utf-8')))\n"
        "b = PersistedCombinedRequestBudget(ledger)\n"
        "try:\n"
        "    b.reserve_attempt(plan=plan, scenario_id='Scenario-A', request_type='embedding', model='gemini-embedding-001')\n"
        "    print('RESERVED')\n"
        "except CombinedBudgetError:\n"
        "    print('REJECTED')\n"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(ledger), str(plan_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    outputs = [p.communicate(timeout=15)[0].strip() for p in procs]
    assert outputs.count("RESERVED") == 1
    assert outputs.count("REJECTED") == 3
    assert PersistedCombinedRequestBudget(ledger).snapshot().embedding_attempts_used == 1


def test_crash_recovery_and_replay_prevention(tmp_path: Path) -> None:
    ledger = tmp_path / "crash_budget.json"
    plan = _plan()
    b = PersistedCombinedRequestBudget.initialize_run(ledger, run_id="run-crash-1", plan=plan)

    # Duplicate run_id rejected (replay prevention)
    with pytest.raises(CombinedBudgetError, match="Duplicate run_id"):
        PersistedCombinedRequestBudget.initialize_run(ledger, run_id="run-crash-1", plan=plan)

    # Crash after reservation -> remains consumed on restart
    r1 = b.reserve_attempt(plan=plan, scenario_id="Scenario-A", request_type="embedding", model="gemini-embedding-001")
    assert r1 is not None
    restarted_1 = PersistedCombinedRequestBudget(ledger)
    assert restarted_1.snapshot().reservations[r1].state == "reserved"
    assert restarted_1.snapshot().embedding_attempts_used == 1

    # Crash after dispatch_started -> remains dispatch_started / conservative on restart
    r2 = restarted_1.reserve_attempt(plan=plan, scenario_id="Scenario-B", request_type="embedding", model="gemini-embedding-001")
    assert r2 is not None
    restarted_1.transition(r2, "dispatch_started")
    restarted_2 = PersistedCombinedRequestBudget(ledger)
    assert restarted_2.snapshot().reservations[r2].state == "dispatch_started"
    assert restarted_2.snapshot().embedding_attempts_used == 2
