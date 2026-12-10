"""Tests for Phase 5.9.11 live RAG evaluation preflight and fail-closed gates."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.verify_rag_generation_live import main as preflight_main


def test_preflight_succeeds_offline_with_zero_external_calls(tmp_path: Path) -> None:
    report_path = tmp_path / "preflight.json"
    rc = preflight_main(["--preflight", "--report-path", str(report_path)])
    assert rc == 0
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["readiness_status"] == "ready_for_user_review"
    assert data["external_generation_requests"] == 0
    assert data["external_embedding_requests"] == 0
    assert len(data["proposed_scenarios"]) == 5


def test_live_mode_fails_closed_without_authorization() -> None:
    rc = preflight_main(["--live"])
    assert rc == 2
