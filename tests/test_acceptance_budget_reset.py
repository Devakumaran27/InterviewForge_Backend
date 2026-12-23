"""Three essential offline tests for operator-controlled acceptance-budget reset."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.reset_acceptance_budget import main as reset_main


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_reset_requires_explicit_confirmation(tmp_path: Path) -> None:
    """Test 1: Calling reset without --confirm-reset fails closed without modifying files."""
    single_file = tmp_path / "live_acceptance_budget.json"
    _write_json(single_file, {"generation_consumed": 20, "embedding_consumed": 7})

    exit_code = reset_main(["--scope", "single", "--ledger-dir", str(tmp_path)])

    assert exit_code != 0
    assert json.loads(single_file.read_text(encoding="utf-8")) == {
        "generation_consumed": 20,
        "embedding_consumed": 7,
    }
    assert not (tmp_path / "backups").exists()


def test_reset_creates_backup_and_preserves_provider_ledgers(tmp_path: Path) -> None:
    """Test 2: Confirmed reset writes a timestamped backup and never alters provider ledgers."""
    single_file = tmp_path / "live_acceptance_budget.json"
    ledger_file = tmp_path / "ledger_gemini_default_gemini-3_5-flash-lite_live.json"
    original_budget = {"generation_consumed": 20, "embedding_consumed": 7}
    original_ledger = {"provider": "gemini", "consumed_requests": 12, "consumed_tokens": 4500}
    _write_json(single_file, original_budget)
    _write_json(ledger_file, original_ledger)

    exit_code = reset_main(["--confirm-reset", "--scope", "single", "--ledger-dir", str(tmp_path)])

    assert exit_code == 0
    assert json.loads(single_file.read_text(encoding="utf-8")) == {
        "generation_consumed": 0,
        "embedding_consumed": 0,
    }
    backups = list((tmp_path / "backups").glob("live_acceptance_budget.backup_*.json"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text(encoding="utf-8")) == original_budget
    assert json.loads(ledger_file.read_text(encoding="utf-8")) == original_ledger


def test_reset_scope_isolation(tmp_path: Path) -> None:
    """Test 3: Scope 'single' preserves multi budget, and malformed JSON fails safely."""
    single_file = tmp_path / "live_acceptance_budget.json"
    multi_file = tmp_path / "multi_llm_acceptance_budget.json"
    _write_json(single_file, {"generation_consumed": 20, "embedding_consumed": 7})
    _write_json(multi_file, {"generation_consumed": 11, "embedding_consumed": 0})

    exit_code = reset_main(["--confirm-reset", "--scope", "single", "--ledger-dir", str(tmp_path)])

    assert exit_code == 0
    assert json.loads(single_file.read_text(encoding="utf-8")) == {"generation_consumed": 0, "embedding_consumed": 0}
    assert json.loads(multi_file.read_text(encoding="utf-8")) == {"generation_consumed": 11, "embedding_consumed": 0}

    multi_file.write_text("{invalid-json", encoding="utf-8")
    bad_code = reset_main(["--confirm-reset", "--scope", "multi", "--ledger-dir", str(tmp_path)])
    assert bad_code != 0
    assert multi_file.read_text(encoding="utf-8") == "{invalid-json"
