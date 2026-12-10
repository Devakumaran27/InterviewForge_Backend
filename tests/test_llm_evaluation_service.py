"""Unit tests for LLMEvaluationService (timeout, duplicate IDs, empty, live rejection)."""

from __future__ import annotations

import asyncio

import pytest

from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
)
from app.services.llm_evaluation_service import (
    LLMEvaluationService,
    LiveEvaluationNotAuthorizedError,
)


def _case(cid: str) -> EvaluationCase:
    return EvaluationCase(
        case_id=cid,
        category=EvaluationCaseType.INSUFFICIENT_EVIDENCE,
        benchmark_split=EvaluationDatasetSplit.DEV,
        query=f"Query {cid}",
        expected_abstention=True,
        fixture_response={"status": "insufficient_evidence", "claims": [], "source_ids": []},
    )


def test_service_rejects_live_empty_and_duplicate_ids_and_handles_timeout() -> None:
    svc = LLMEvaluationService(case_timeout_seconds=0.05, live_authorized=False)

    with pytest.raises(LiveEvaluationNotAuthorizedError):
        asyncio.run(
            svc.evaluate_dataset(
                [_case("c1")],
                dataset_version="1.0.0",
                dataset_sha256="a" * 64,
                mode=EvaluationExecutionMode.LIVE,
            )
        )

    with pytest.raises(ValueError, match="No evaluation cases"):
        asyncio.run(
            svc.evaluate_dataset(
                [],
                dataset_version="1.0.0",
                dataset_sha256="a" * 64,
            )
        )

    with pytest.raises(ValueError, match="Duplicate case_id"):
        asyncio.run(
            svc.evaluate_dataset(
                [_case("dup"), _case("dup")],
                dataset_version="1.0.0",
                dataset_sha256="a" * 64,
            )
        )

    async def _slow_runner(_c: EvaluationCase):  # type: ignore[no-untyped-def]
        await asyncio.sleep(0.5)
        raise AssertionError("Should have timed out")

    rep = asyncio.run(
        svc.evaluate_dataset(
            [_case("t1")],
            dataset_version="1.0.0",
            dataset_sha256="a" * 64,
            mode=EvaluationExecutionMode.OFFLINE_PIPELINE,
            pipeline_runner=_slow_runner,
        )
    )
    assert len(rep.failures) == 1
    assert rep.failures[0].failure_type == "infrastructure_error"
