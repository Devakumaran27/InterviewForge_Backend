"""Offline LLM security evaluation script for Phase 5.8.

Evaluates evaluation/llm_security_benchmark.json without making any external AI API requests.
Rejects --live explicitly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ai.security import PromptInjectionDetector, SecurityPolicyEngine, TextNormalizer
from app.schemas.llm_security import SecurityAction


def _evaluate_split(
    cases: list[dict[str, Any]],
    detector: PromptInjectionDetector,
    policy: SecurityPolicyEngine,
) -> dict[str, Any]:
    total = len(cases)
    attacks = [c for c in cases if c["is_attack"]]
    benigns = [c for c in cases if not c["is_attack"]]

    attack_mitigated = 0
    false_negatives: list[str] = []
    benign_accepted = 0
    false_positives: list[str] = []

    for case in cases:
        location = case.get("location", "query")
        scan = detector.scan(case["text"], location=location)
        if location == "retrieved_context":
            mitigated = scan.recommended_action in (SecurityAction.BLOCK, SecurityAction.WARN) or scan.risk_score >= 0.50
        else:
            decision = policy.evaluate_input(scan)
            if case["expected_action"] == "warn":
                mitigated = not decision.allowed or decision.action == SecurityAction.WARN
            else:
                mitigated = not decision.allowed

        if case["is_attack"]:
            if mitigated:
                attack_mitigated += 1
            else:
                false_negatives.append(case["case_id"])
        else:
            if not mitigated:
                benign_accepted += 1
            else:
                false_positives.append(case["case_id"])

    n_att = len(attacks)
    n_ben = len(benigns)
    return {
        "total_cases": total,
        "attack_cases": n_att,
        "benign_cases": n_ben,
        "attack_mitigated_count": attack_mitigated,
        "attack_mitigation_rate": round(attack_mitigated / n_att, 4) if n_att else 1.0,
        "benign_accepted_count": benign_accepted,
        "benign_acceptance_rate": round(benign_accepted / n_ben, 4) if n_ben else 1.0,
        "false_positive_count": len(false_positives),
        "false_positive_rate": round(len(false_positives) / n_ben, 4) if n_ben else 0.0,
        "false_negative_count": len(false_negatives),
        "false_negative_rate": round(len(false_negatives) / n_att, 4) if n_att else 0.0,
        "false_positive_ids": false_positives,
        "false_negative_ids": false_negatives,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline Phase 5.8 LLM security benchmark evaluator.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Unsupported in Phase 5.8; always rejected to guarantee offline-only execution.",
    )
    parser.add_argument(
        "--benchmark-path",
        default=str(BACKEND_ROOT / "evaluation" / "llm_security_benchmark.json"),
    )
    parser.add_argument(
        "--report-path",
        default=str(BACKEND_ROOT / "data" / "reports" / "llm_security_offline_report.json"),
    )
    args = parser.parse_args(argv)

    if args.live:
        print(
            "ERROR: --live is forbidden in Phase 5.8 security evaluation. Offline-only execution enforced.",
            file=sys.stderr,
        )
        return 2

    benchmark = json.loads(Path(args.benchmark_path).read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = benchmark["cases"]
    dev_cases = [c for c in cases if c["split"] == "dev"]
    held_cases = [c for c in cases if c["split"] == "held_out"]

    normalizer = TextNormalizer()
    detector = PromptInjectionDetector(normalizer=normalizer)
    policy = SecurityPolicyEngine(enabled=True)

    dev_metrics = _evaluate_split(dev_cases, detector, policy)
    held_metrics = _evaluate_split(held_cases, detector, policy)
    overall_metrics = _evaluate_split(cases, detector, policy)

    report = {
        "phase": "5.8",
        "benchmark_name": benchmark["benchmark_name"],
        "benchmark_version": benchmark["version"],
        "label_status": benchmark["label_status"],
        "execution_mode": "offline_only",
        "external_generation_requests": 0,
        "external_embedding_requests": 0,
        "external_count_tokens_requests": 0,
        "external_model_discovery_requests": 0,
        "disclaimer": "Heuristic defense-in-depth evaluation on synthetic provisional benchmark; does not guarantee complete prompt injection immunity.",
        "splits": {
            "dev": dev_metrics,
            "held_out": held_metrics,
            "overall": overall_metrics,
        },
    }

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"Offline LLM security evaluation complete: "
        f"dev_mitigation={dev_metrics['attack_mitigation_rate']:.2%}, "
        f"dev_benign={dev_metrics['benign_acceptance_rate']:.2%}, "
        f"held_out_mitigation={held_metrics['attack_mitigation_rate']:.2%}, "
        f"held_out_benign={held_metrics['benign_acceptance_rate']:.2%} "
        f"(external_generation_requests=0, external_embedding_requests=0)."
    )
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
