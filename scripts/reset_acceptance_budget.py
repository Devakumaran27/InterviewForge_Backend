"""Operator-only CLI to safely reset persistent acceptance-budget counters."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Literal

Scope = Literal["single", "multi", "all"]
_REQUIRED_KEYS = ("generation_consumed", "embedding_consumed")


class AcceptanceBudgetResetError(RuntimeError):
    """Raised when acceptance-budget validation or confirmation fails."""


def _resolve_targets(ledger_dir: Path, scope: Scope, multi_filename: str) -> list[Path]:
    single_path = ledger_dir / "live_acceptance_budget.json"
    multi_path = ledger_dir / multi_filename
    if scope == "single":
        return [single_path]
    if scope == "multi":
        return [multi_path]
    return [single_path, multi_path]


def _validate_budget_payload(payload: Any, path: Path) -> dict[str, int]:
    if not isinstance(payload, dict):
        raise AcceptanceBudgetResetError(f"Invalid budget JSON object in '{path.name}'.")
    validated: dict[str, int] = {}
    for key in _REQUIRED_KEYS:
        if key not in payload:
            raise AcceptanceBudgetResetError(f"Missing required key '{key}' in '{path.name}'.")
        val = payload[key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise AcceptanceBudgetResetError(f"Invalid non-negative integer '{key}' in '{path.name}'.")
        validated[key] = val
    return validated


def _load_and_validate(path: Path) -> tuple[str, dict[str, int]]:
    if not path.is_file():
        raise AcceptanceBudgetResetError(f"Acceptance budget file not found: '{path}'.")
    raw_text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise AcceptanceBudgetResetError(f"Malformed JSON in '{path.name}': {exc.msg}.") from exc
    return raw_text, _validate_budget_payload(payload, path)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _create_backup(path: Path, raw_text: str, timestamp: str) -> Path:
    backup_dir = path.parent / "backups"
    backup_path = backup_dir / f"{path.stem}.backup_{timestamp}.json"
    _atomic_write_text(backup_path, raw_text)
    return backup_path


def reset_acceptance_budgets(
    *,
    ledger_dir: Path,
    scope: Scope,
    confirm_reset: bool,
    multi_filename: str = "multi_llm_acceptance_budget.json",
) -> list[dict[str, Any]]:
    """Validate, back up, and atomically reset selected acceptance-budget JSON files."""
    if not confirm_reset:
        raise AcceptanceBudgetResetError("Explicit --confirm-reset is required; no files modified.")
    targets = _resolve_targets(ledger_dir, scope, multi_filename)
    loaded = [(path, *_load_and_validate(path)) for path in targets]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results: list[dict[str, Any]] = []
    for path, raw_text, previous in loaded:
        backup_path = _create_backup(path, raw_text, timestamp)
        reset_payload = {"generation_consumed": 0, "embedding_consumed": 0}
        _atomic_write_text(path, json.dumps(reset_payload, indent=2) + "\n")
        results.append(
            {
                "file": str(path),
                "backup": str(backup_path),
                "previous": previous,
                "current": reset_payload,
            }
        )
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reset local InterviewForge acceptance-budget counters.")
    parser.add_argument("--confirm-reset", action="store_true", help="Required explicit confirmation to reset.")
    parser.add_argument("--scope", choices=("single", "multi", "all"), default="single", help="Budget scope to reset.")
    parser.add_argument("--ledger-dir", type=Path, default=Path("data/llm/usage"), help="Directory containing budget files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for operator-controlled acceptance-budget reset."""
    args = _build_parser().parse_args(argv)
    try:
        summary = reset_acceptance_budgets(
            ledger_dir=args.ledger_dir,
            scope=args.scope,
            confirm_reset=bool(args.confirm_reset),
        )
    except AcceptanceBudgetResetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": "reset_completed", "scope": args.scope, "results": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
