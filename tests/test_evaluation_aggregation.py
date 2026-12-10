"""Unit tests for QualityReportAggregator."""

from __future__ import annotations

from app.ai.evaluation.report_aggregator import QualityReportAggregator
from app.schemas.llm_evaluation import EvaluationExecutionMode


def test_aggregator_empty_slice_returns_none_rates() -> None:
    agg = QualityReportAggregator()
    report = agg.build_report(
        results=[],
        failures=[],
        dataset_version="1.0.0",
        dataset_sha256="0" * 64,
        execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
    )
    assert report.overall_metrics.total_cases == 0
    assert report.overall_metrics.expected_decision_accuracy is None
    assert report.overall_metrics.strict_grounded_claim_rate is None
