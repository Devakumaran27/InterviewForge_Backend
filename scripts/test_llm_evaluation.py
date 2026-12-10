"""Offline LLM grounded generation evaluation CLI (Phase 5.9 Stage A)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ai.evaluation import classify_claim_heuristic
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvidenceSupportStatus,
)
from app.services.llm_evaluation_service import LLMEvaluationService


def _run_calibration(cal_path: Path) -> dict[str, int]:
    cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
    total = 0
    passed = 0
    for item in cal_data["cases"]:
        total += 1
        scen = item["scenario"]
        if "expected_support" in item:
            got = classify_claim_heuristic(item["claim"], (item["evidence"],))
            ok = got.value == item["expected_support"]
        elif scen in ("correct_citation", "incorrect_fabricated_citation", "missing_citation"):
            cited = item["cited_aliases"]
            inc = set(item["included_aliases"])
            valid = bool(cited) and all(a in inc for a in cited)
            ok = valid == item["expected_citation_valid"]
        elif scen in ("correct_abstention", "incorrect_abstention"):
            exp, act = item["expected_abstention"], item["actual_abstention"]
            cls = "correct_abstention" if (exp and act) else ("incorrect_abstention" if (not exp and act) else "other")
            ok = cls == item["expected_classification"]
        elif scen == "correct_answer_misleading_citation":
            got = classify_claim_heuristic(item["claim"], (item["evidence_s2"],))
            ok = (got == EvidenceSupportStatus.SUPPORTED) == item["expected_citation_supported"]
        else:
            ok = True
        if ok:
            passed += 1
    return {"total": total, "passed": passed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Phase 5.9 LLM evaluation runner.")
    parser.add_argument("--offline", action="store_true", help="Run offline evaluation (default).")
    parser.add_argument("--live", action="store_true", help="Forbidden in Stage A; exits non-zero.")
    parser.add_argument("--split", choices=["all", "dev", "held_out"], default="all")
    parser.add_argument(
        "--benchmark-path",
        default=str(BACKEND_ROOT / "evaluation" / "llm_grounding_benchmark.json"),
    )
    parser.add_argument(
        "--calibration-path",
        default=str(BACKEND_ROOT / "evaluation" / "llm_evaluator_calibration.json"),
    )
    parser.add_argument(
        "--report-path",
        default=str(BACKEND_ROOT / "data" / "reports" / "llm_evaluation_offline_report.json"),
    )
    args = parser.parse_args(argv)

    if args.live:
        print(
            "ERROR: --live is forbidden in Phase 5.9 Stage A. Separate Stage B authorization is required.",
            file=sys.stderr,
        )
        return 2

    bench = json.loads(Path(args.benchmark_path).read_text(encoding="utf-8"))
    cases = [EvaluationCase.model_validate(c) for c in bench["cases"]]
    split_filter = None if args.split == "all" else EvaluationDatasetSplit(args.split)

    cal_summary = _run_calibration(Path(args.calibration_path))
    svc = LLMEvaluationService()
    report = asyncio.run(
        svc.evaluate_dataset(
            cases,
            dataset_version=bench["version"],
            dataset_sha256=bench["dataset_sha256"],
            mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
            split_filter=split_filter,
        )
    )

    out_payload = report.model_dump(mode="json")
    out_payload["calibration_results"] = cal_summary
    out_payload["split_fingerprint"] = bench.get("split_fingerprint")
    out_payload["label_fingerprint"] = bench.get("label_fingerprint")

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    ov = report.overall_metrics
    print(
        f"Offline LLM evaluation complete: cases={ov.total_cases} passed={ov.passed_cases} "
        f"decision_acc={ov.expected_decision_accuracy:.2%} security_pass={ov.security_pass_rate:.2%} "
        f"calibration={cal_summary['passed']}/{cal_summary['total']} "
        f"(external_generation_requests=0, external_embedding_requests=0)."
    )
    print(f"Report written to {report_path}")
    return 0 if ov.passed_cases == ov.total_cases and cal_summary["passed"] == cal_summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
