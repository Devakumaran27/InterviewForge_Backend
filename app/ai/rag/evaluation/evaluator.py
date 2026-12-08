import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

from psycopg import AsyncConnection

from app.ai.rag.embeddings.embedding_service import EmbeddingProvider
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.ai.rag.evaluation.metrics import compute_query_metrics_at_k, deduplicate_ranked_ids
from app.ai.rag.evaluation.threshold_calibrator import SimilarityThresholdCalibrator
from app.schemas.retrieval import RetrievalFilters, RetrievalRequest, RetrievalResult
from app.schemas.retrieval_evaluation import (
    AggregateEvaluationMetrics,
    ErrorAnalysisItem,
    PerQueryEvaluationResult,
    RankedRetrievalItem,
    RetrievalBenchmarkCase,
    RetrievalBenchmarkDataset,
    RetrievalEvaluationConfiguration,
    RetrievalEvaluationReport,
)
from app.services.retrieval_service import RetrievalService


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile over sorted numeric values."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 2)


class RetrievalEvaluator:
    """Reproducible RAG retrieval evaluator supporting offline mocked and controlled live runs."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        eval_config: RetrievalEvaluationConfiguration | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.eval_config = eval_config or RetrievalEvaluationConfiguration()

    @staticmethod
    def load_and_validate_benchmark(
        benchmark_path: Path | str = Path("evaluation/retrieval_benchmark.json"),
        questions_path: Path | str = Path("data/processed/mvp_questions.json"),
        resources_path: Path | str = Path("data/processed/mvp_learning_resources.json"),
    ) -> RetrievalBenchmarkDataset:
        dataset = RetrievalBenchmarkDataset.model_validate_json(
            Path(benchmark_path).read_text(encoding="utf-8")
        )
        qs = json.loads(Path(questions_path).read_text(encoding="utf-8"))
        rs = json.loads(Path(resources_path).read_text(encoding="utf-8"))
        dataset.validate_against_catalog(
            valid_question_ids={q["question_id"] for q in qs},
            valid_resource_ids={r["resource_id"] for r in rs},
        )
        return dataset

    @staticmethod
    def compute_benchmark_fingerprint(
        benchmark_path: Path | str = Path("evaluation/retrieval_benchmark.json"),
    ) -> str:
        return hashlib.sha256(Path(benchmark_path).read_bytes()).hexdigest()

    @staticmethod
    def compute_corpus_fingerprint(
        questions_path: Path | str = Path("data/processed/mvp_questions.json"),
        resources_path: Path | str = Path("data/processed/mvp_learning_resources.json"),
    ) -> str:
        h = hashlib.sha256()
        for p in (Path(questions_path), Path(resources_path)):
            h.update(p.read_bytes())
        return h.hexdigest()

    @staticmethod
    def _check_filter_and_security(
        case: RetrievalBenchmarkCase,
        res: RetrievalResult,
        returned_ids: list[str],
    ) -> tuple[bool, bool]:
        """Verify mandatory filter compliance and absence of restricted data leakage."""
        filters = case.metadata_filters
        filter_ok = True
        leak_found = False

        if any(sid in case.excluded_source_ids for sid in returned_ids):
            filter_ok = False
        if any(sid.startswith("eval_") for sid in returned_ids):
            leak_found = True

        for ch in res.chunks:
            if filters.domain and ch.domain.lower() != filters.domain.lower():
                filter_ok = False
            if filters.skill and ch.skill.lower() != filters.skill.lower():
                filter_ok = False
            if filters.difficulty and ch.difficulty.lower() != filters.difficulty.lower():
                filter_ok = False
            if filters.role_tags and not ({r.lower() for r in ch.role_tags} & {r.lower() for r in filters.role_tags}):
                filter_ok = False

        if case.retrieval_purpose in ("candidate_question", "candidate_resource"):
            if res.questions:
                leak_found = True
            if "Reference Answer" in res.context.context_text or "Expected Concepts" in res.context.context_text:
                leak_found = True
        return filter_ok, leak_found

    @staticmethod
    def aggregate_at_k(
        per_query_results: list[PerQueryEvaluationResult],
        k: int,
    ) -> AggregateEvaluationMetrics:
        if not per_query_results:
            return AggregateEvaluationMetrics(
                k=k,
                query_count=0,
                evaluable_query_count=0,
                precision_at_k=0.0,
                precision_over_returned=0.0,
                recall_at_k=0.0,
                max_achievable_recall_at_k=0.0,
                f1_at_k=0.0,
                mrr=0.0,
                hit_rate_at_k=0.0,
                ndcg_at_k=0.0,
                empty_result_rate=0.0,
                correct_abstention_rate=None,
                incorrect_abstention_rate=0.0,
                filter_compliance_rate=1.0,
                duplicate_result_rate=0.0,
                restricted_data_leakage_rate=0.0,
            )

        k_key = str(k)
        evaluable = [r for r in per_query_results if not r.expected_empty_result]
        empty_expected = [r for r in per_query_results if r.expected_empty_result]

        def _mean(key: str) -> float:
            if not evaluable:
                return 0.0
            return round(sum(r.metrics_by_k[k_key][key] for r in evaluable) / float(len(evaluable)), 6)

        total_n = float(len(per_query_results))
        empty_rate = round(sum(1 for r in per_query_results if r.returned_count == 0) / total_n, 6)
        correct_abst_rate = (
            round(sum(1 for r in empty_expected if r.correct_abstention) / float(len(empty_expected)), 6)
            if empty_expected
            else None
        )
        incorrect_abst_rate = round(sum(1 for r in per_query_results if r.incorrect_abstention) / total_n, 6)

        return AggregateEvaluationMetrics(
            k=k,
            query_count=len(per_query_results),
            evaluable_query_count=len(evaluable),
            failed_query_count=sum(1 for r in per_query_results if r.retrieval_failed),
            precision_at_k=_mean("precision_at_k"),
            precision_over_returned=_mean("precision_over_returned"),
            recall_at_k=_mean("recall_at_k"),
            max_achievable_recall_at_k=_mean("max_achievable_recall_at_k"),
            f1_at_k=_mean("f1_at_k"),
            mrr=_mean("reciprocal_rank"),
            hit_rate_at_k=_mean("hit_rate_at_k"),
            ndcg_at_k=_mean("ndcg_at_k"),
            empty_result_rate=empty_rate,
            correct_abstention_rate=correct_abst_rate,
            incorrect_abstention_rate=incorrect_abst_rate,
            filter_compliance_rate=round(sum(1 for r in per_query_results if r.filter_compliant) / total_n, 6),
            duplicate_result_rate=round(sum(1 for r in per_query_results if r.duplicate_count > 0) / total_n, 6),
            restricted_data_leakage_rate=round(sum(1 for r in per_query_results if r.leakage_detected) / total_n, 6),
        )

    @staticmethod
    def diagnose_errors(
        cases_by_id: dict[str, RetrievalBenchmarkCase],
        per_query_results: list[PerQueryEvaluationResult],
    ) -> list[ErrorAnalysisItem]:
        items: list[ErrorAnalysisItem] = []
        for pq in per_query_results:
            case = cases_by_id[pq.evaluation_id]
            if not pq.filter_compliant:
                items.append(
                    ErrorAnalysisItem(
                        evaluation_id=pq.evaluation_id,
                        error_category="filter_compliance_violation",
                        root_cause_type="retrieval_implementation_problem",
                        details="Returned item violated metadata filter or excluded_source_ids.",
                    )
                )
            if pq.incorrect_abstention:
                items.append(
                    ErrorAnalysisItem(
                        evaluation_id=pq.evaluation_id,
                        error_category="incorrect_empty_result",
                        root_cause_type="metadata_normalization_problem"
                        if case.metadata_filters.domain
                        else "dataset_coverage_problem",
                        details="Expected relevant records but retrieval returned 0 results.",
                    )
                )
                continue
            if case.expected_empty_result and pq.returned_count > 0:
                items.append(
                    ErrorAnalysisItem(
                        evaluation_id=pq.evaluation_id,
                        error_category="failed_abstention_on_out_of_domain",
                        root_cause_type="metadata_normalization_problem",
                        details="Out-of-domain query returned non-empty results without threshold filtering.",
                    )
                )
                continue
            if not case.expected_empty_result and pq.ranked_items:
                top1 = pq.ranked_items[0]
                if top1.relevance_grade == 0:
                    items.append(
                        ErrorAnalysisItem(
                            evaluation_id=pq.evaluation_id,
                            error_category="irrelevant_top1",
                            root_cause_type="embedding_relevance_problem",
                            details=f"Top-1 result '{top1.source_id}' (skill={top1.skill}) has relevance_grade=0.",
                        )
                    )
                m5 = pq.metrics_by_k.get("5", {})
                if m5.get("recall_at_k", 0.0) < m5.get("max_achievable_recall_at_k", 0.0):
                    items.append(
                        ErrorAnalysisItem(
                            evaluation_id=pq.evaluation_id,
                            error_category="missing_relevant_records_at_5",
                            root_cause_type="embedding_relevance_problem",
                            details=f"Recall@5 ({m5.get('recall_at_k', 0.0):.3f}) < ceiling ({m5.get('max_achievable_recall_at_k', 0.0):.3f}).",
                        )
                    )
        return items

    async def evaluate(
        self,
        dataset: RetrievalBenchmarkDataset,
        conn: AsyncConnection,
        provider: EmbeddingProvider | None = None,
        quota_manager: QuotaManager | None = None,
        split_filter: str | None = None,
        frozen_dev_threshold: float | None = None,
        has_frozen_dev_threshold: bool = False,
    ) -> RetrievalEvaluationReport:
        t_bench_start = time.perf_counter()
        wait_before = quota_manager.total_wait_seconds if quota_manager is not None else 0.0
        cases = [c for c in dataset.cases if split_filter is None or c.split == split_filter]
        cases_by_id = {c.evaluation_id: c for c in cases}
        per_query: list[PerQueryEvaluationResult] = []
        total_api_requests = 0
        cache_hits = 0
        incomplete_eval = False

        for case in cases:
            req_filters = RetrievalFilters(
                domain=case.metadata_filters.domain,
                skill=case.metadata_filters.skill,
                difficulty=case.metadata_filters.difficulty,
                role_tags=list(case.metadata_filters.role_tags),
                document_type=case.metadata_filters.document_type,
                review_status=case.metadata_filters.review_status,
                excluded_question_ids=list(set(case.metadata_filters.excluded_question_ids) | set(case.excluded_source_ids)),
                top_k=self.eval_config.max_k,
                min_similarity=case.metadata_filters.min_similarity,
            )
            req = RetrievalRequest(
                retrieval_purpose=case.retrieval_purpose,
                explicit_query=case.query_text,
                filters=req_filters,
            )
            res = await self.retrieval_service.retrieve(
                request=req,
                conn=conn,
                provider=provider,
                quota_manager=quota_manager,
            )
            total_api_requests += res.metrics.external_api_requests
            if res.metrics.cache_hit:
                cache_hits += 1

            raw_ids = [c.source_record_id for c in res.chunks]
            unique_ids, dup_count = deduplicate_ranked_ids(raw_ids, excluded_ids=set(case.excluded_source_ids))
            filter_ok, leak_found = self._check_filter_and_security(case, res, raw_ids)

            ranked_items = [
                RankedRetrievalItem(
                    rank=idx,
                    source_id=ch.source_record_id,
                    similarity=ch.similarity,
                    skill=ch.skill,
                    domain=ch.domain,
                    difficulty=ch.difficulty,
                    role_tags=ch.role_tags,
                    relevance_grade=case.graded_relevance.get(ch.source_record_id, 0),
                )
                for idx, ch in enumerate(res.chunks, start=1)
            ]

            metrics_by_k = {
                str(k): compute_query_metrics_at_k(unique_ids, case.graded_relevance, k)
                for k in self.eval_config.top_k_values
            }

            is_empty = len(unique_ids) == 0
            retrieval_failed = res.status == "failed"
            if retrieval_failed:
                incomplete_eval = True
            per_query.append(
                PerQueryEvaluationResult(
                    evaluation_id=case.evaluation_id,
                    split=case.split,
                    query_category=case.query_category,
                    retrieval_purpose=case.retrieval_purpose,
                    expected_empty_result=case.expected_empty_result,
                    returned_count=len(unique_ids),
                    relevant_count=len(case.expected_relevant_ids),
                    correct_abstention=(
                        (is_empty and not retrieval_failed) if case.expected_empty_result else None
                    ),
                    incorrect_abstention=(is_empty and not case.expected_empty_result),
                    retrieval_failed=retrieval_failed,
                    error_message=res.errors[0] if res.errors else None,
                    filter_compliant=filter_ok,
                    duplicate_count=dup_count + res.metrics.excluded_duplicate_count,
                    leakage_detected=leak_found,
                    query_embedding_duration_ms=res.metrics.query_embedding_duration_ms,
                    db_search_duration_ms=res.metrics.db_search_duration_ms,
                    context_build_duration_ms=res.metrics.context_build_duration_ms,
                    total_duration_ms=res.metrics.total_duration_ms,
                    cache_hit=res.metrics.cache_hit,
                    external_api_requests=res.metrics.external_api_requests,
                    ranked_items=ranked_items,
                    metrics_by_k=metrics_by_k,
                )
            )

        top_k_comp = {
            str(k): self.aggregate_at_k(per_query, k)
            for k in self.eval_config.top_k_values
        }
        dev_results = [r for r in per_query if r.split == "dev"]
        held_results = [r for r in per_query if r.split == "held_out"]
        dev_m5 = self.aggregate_at_k(dev_results, 5) if dev_results else None
        held_m5 = self.aggregate_at_k(held_results, 5) if held_results else None

        categories = sorted({r.query_category for r in per_query})
        cat_m5 = {
            cat: self.aggregate_at_k([r for r in per_query if r.query_category == cat], 5)
            for cat in categories
        }

        if has_frozen_dev_threshold:
            dev_sweep = []
            selected_thr = frozen_dev_threshold
            held_at_thr = (
                SimilarityThresholdCalibrator.evaluate_threshold(
                    cases_by_id=cases_by_id,
                    per_query_results=per_query,
                    min_similarity=frozen_dev_threshold,
                    k=5,
                    split="held_out",
                )
                if held_results
                else None
            )
        else:
            dev_sweep, selected_thr, held_at_thr = SimilarityThresholdCalibrator.calibrate(
                cases=cases,
                per_query_results=per_query,
                thresholds=self.eval_config.thresholds,
                k=5,
            )

        cold_totals = sorted(r.total_duration_ms for r in per_query if not r.cache_hit)
        warm_totals = sorted(r.total_duration_ms for r in per_query if r.cache_hit)
        all_totals = sorted(r.total_duration_ms for r in per_query)

        latency_summary: dict[str, Any] = {
            "percentile_method": "linear_interpolation_sorted_index",
            "is_live_measurement": self.eval_config.execution_mode == "live",
            "mean_total_ms": round(statistics.mean(all_totals), 2) if all_totals else 0.0,
            "median_total_ms": round(statistics.median(all_totals), 2) if all_totals else 0.0,
            "p95_total_ms": _percentile(all_totals, 95.0),
            "max_total_ms": round(max(all_totals), 2) if all_totals else 0.0,
            "cold_cache_count": len(cold_totals),
            "warm_cache_count": len(warm_totals),
            "cold_cache_mean_ms": round(statistics.mean(cold_totals), 2) if cold_totals else 0.0,
            "warm_cache_mean_ms": round(statistics.mean(warm_totals), 2) if warm_totals else 0.0,
            "cache_hit_rate": round(cache_hits / float(len(per_query)), 6) if per_query else 0.0,
        }

        security_summary = {
            "filter_compliance_rate": top_k_comp.get("5", top_k_comp[str(self.eval_config.top_k_values[0])]).filter_compliance_rate
            if top_k_comp
            else 1.0,
            "restricted_data_leakage_rate": top_k_comp.get("5", top_k_comp[str(self.eval_config.top_k_values[0])]).restricted_data_leakage_rate
            if top_k_comp
            else 0.0,
            "postgres_bypassrls_limitation_documented": True,
        }

        total_bench_ms = round((time.perf_counter() - t_bench_start) * 1000.0, 2)
        quota_wait_ms = (
            round((quota_manager.total_wait_seconds - wait_before) * 1000.0, 2)
            if quota_manager is not None
            else 0.0
        )

        return RetrievalEvaluationReport(
            execution_mode=self.eval_config.execution_mode,
            note=(
                "Offline mocked evaluation only; mocked similarity scores do NOT represent live Gemini semantic retrieval quality."
                if self.eval_config.execution_mode == "offline_mocked"
                else "Exploratory live Gemini query-embedding evaluation against Supabase pgvector; benchmark labels remain provisional until human review."
            ),
            dataset_fingerprint=self.compute_corpus_fingerprint(),
            benchmark_fingerprint=self.compute_benchmark_fingerprint(),
            benchmark_version=dataset.benchmark_version,
            review_status=dataset.review_status,
            split_counts={"dev": len(dev_results), "held_out": len(held_results), "total": len(per_query)},
            incomplete_evaluation=incomplete_eval,
            configuration=self.eval_config,
            top_k_comparison=top_k_comp,
            dev_metrics_at_5=dev_m5,
            held_out_metrics_at_5=held_m5,
            category_metrics_at_5=cat_m5,
            threshold_sweep_dev=dev_sweep,
            selected_dev_threshold=selected_thr,
            held_out_at_selected_threshold=held_at_thr,
            latency_summary=latency_summary,
            security_summary=security_summary,
            error_analysis=self.diagnose_errors(cases_by_id, per_query),
            per_query_results=per_query,
            external_api_requests=total_api_requests,
            api_requests_avoided=cache_hits,
            quota_wait_duration_ms=quota_wait_ms,
            total_benchmark_duration_ms=total_bench_ms,
            limitations=[
                "Small benchmark sample size (20 dev + 10 held_out queries).",
                "Relevance labels are provisional and require human review prior to production threshold freeze.",
                "Some corpus skills (e.g. pgvector, chunking, langchain, mcp) have only 1 question record, capping max Recall@K.",
                "Database runtime uses postgres role (BYPASSRLS); least-privilege runtime role planned.",
            ],
        )
