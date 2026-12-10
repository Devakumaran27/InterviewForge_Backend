"""Dataset integrity, split separation, and fingerprint tests for Phase 5.9."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.schemas.llm_evaluation import EvaluationCase


def test_grounding_benchmark_has_60_unique_cases_and_valid_splits() -> None:
    path = Path("evaluation/llm_grounding_benchmark.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = [EvaluationCase.model_validate(c) for c in data["cases"]]
    assert len(cases) >= 60

    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids))

    dev_queries = {c.query for c in cases if c.benchmark_split.value == "dev"}
    held_queries = {c.query for c in cases if c.benchmark_split.value == "held_out"}
    assert len(dev_queries) == 40
    assert len(held_queries) == 20
    assert dev_queries.isdisjoint(held_queries)

    # Verify deterministic canonical sha256
    base = {
        "benchmark_name": data["benchmark_name"],
        "version": data["version"],
        "label_status": data["label_status"],
        "cases": data["cases"],
    }
    canon = json.dumps(base, sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert hashlib.sha256(canon).hexdigest() == data["dataset_sha256"]
