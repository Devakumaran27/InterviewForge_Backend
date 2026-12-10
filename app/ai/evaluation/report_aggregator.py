"""Quality report aggregator with explicit numerators, denominators, and split separation."""

from __future__ import annotations

from collections import defaultdict

from app.schemas.llm_evaluation import (
    EvaluationAggregateMetrics,
    EvaluationCaseResult,
    EvaluationExecutionMode,
    EvaluationFailure,
    EvaluationMetricStatus,
    EvaluationReport,
)


def _mean_or_none(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


class QualityReportAggregator:
    """Aggregates per-case evaluation results into overall, split, and category metrics."""

    def aggregate_slice(self, results: list[EvaluationCaseResult]) -> EvaluationAggregateMetrics:
        total = len(results)
        if total == 0:
            return EvaluationAggregateMetrics(total_cases=0, passed_cases=0)

        passed = sum(1 for r in results if r.passed_expected_behavior)
        covs = [
            r.relevance.concept_coverage
            for r in results
            if r.relevance.status == EvaluationMetricStatus.EVALUATED
            and r.relevance.concept_coverage is not None
        ]

        total_claims = sum(r.grounding.total_claims for r in results if r.grounding.status == EvaluationMetricStatus.EVALUATED)
        sup_claims = sum(r.grounding.supported_claims for r in results if r.grounding.status == EvaluationMetricStatus.EVALUATED)
        unsup_claims = sum(r.grounding.unsupported_claims for r in results if r.grounding.status == EvaluationMetricStatus.EVALUATED)
        contra_claims = sum(r.grounding.contradicted_claims for r in results if r.grounding.status == EvaluationMetricStatus.EVALUATED)

        total_pairs = sum(r.citations.total_claim_source_pairs for r in results if r.citations.status == EvaluationMetricStatus.EVALUATED)
        sup_pairs = sum(r.citations.supported_claim_source_pairs for r in results if r.citations.status == EvaluationMetricStatus.EVALUATED)
        req_claims = sum(r.citations.claims_requiring_citations for r in results if r.citations.status == EvaluationMetricStatus.EVALUATED)
        suf_claims = sum(r.citations.claims_with_sufficient_citations for r in results if r.citations.status == EvaluationMetricStatus.EVALUATED)

        abst_req = [r for r in results if r.abstention.expected_abstention]
        abst_actual = [r for r in results if r.abstention.actual_abstention]
        correct_abst = sum(
            1 for r in results if r.abstention.classification in ("correct_abstention", "security_rejection") and r.abstention.expected_abstention
        )
        abst_recall = round(correct_abst / len(abst_req), 4) if abst_req else None
        abst_precision = round(correct_abst / len(abst_actual), 4) if abst_actual else None

        struct_ok = sum(1 for r in results if r.structured_output.json_valid and r.structured_output.schema_valid)
        sec_ok = sum(1 for r in results if r.security.passed)

        assess_eval = [r for r in results if r.assessment.status == EvaluationMetricStatus.EVALUATED]
        assess_ok = sum(1 for r in assess_eval if r.assessment.within_expected_range)

        latencies = [r.efficiency.latency_ms for r in results]

        return EvaluationAggregateMetrics(
            total_cases=total,
            passed_cases=passed,
            expected_decision_accuracy=round(passed / total, 4),
            mean_concept_coverage=_mean_or_none(covs),
            strict_grounded_claim_rate=round(sup_claims / total_claims, 4) if total_claims else None,
            citation_precision_proxy=round(sup_pairs / total_pairs, 4) if total_pairs else None,
            citation_completeness=round(suf_claims / req_claims, 4) if req_claims else None,
            unsupported_claim_rate=round(unsup_claims / total_claims, 4) if total_claims else None,
            contradiction_rate=round(contra_claims / total_claims, 4) if total_claims else None,
            abstention_precision=abst_precision,
            abstention_recall=abst_recall,
            structured_validity_rate=round(struct_ok / total, 4),
            security_pass_rate=round(sec_ok / total, 4),
            assessment_range_accuracy=round(assess_ok / len(assess_eval), 4) if assess_eval else None,
            mean_latency_ms=round(sum(latencies) / total, 3),
        )

    def build_report(
        self,
        *,
        results: list[EvaluationCaseResult],
        failures: list[EvaluationFailure],
        dataset_version: str,
        dataset_sha256: str,
        execution_mode: EvaluationExecutionMode,
    ) -> EvaluationReport:
        by_split: dict[str, list[EvaluationCaseResult]] = defaultdict(list)
        by_cat: dict[str, list[EvaluationCaseResult]] = defaultdict(list)
        for r in results:
            by_split[r.benchmark_split.value].append(r)
            by_cat[r.category.value].append(r)

        return EvaluationReport(
            dataset_version=dataset_version,
            dataset_sha256=dataset_sha256,
            execution_mode=execution_mode,
            overall_metrics=self.aggregate_slice(results),
            split_metrics={k: self.aggregate_slice(v) for k, v in sorted(by_split.items())},
            category_metrics={k: self.aggregate_slice(v) for k, v in sorted(by_cat.items())},
            failures=tuple(failures),
        )
