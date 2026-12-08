from app.ai.rag.evaluation.metrics import compute_query_metrics_at_k
from app.schemas.retrieval_evaluation import (
    BenchmarkSplit,
    PerQueryEvaluationResult,
    RetrievalBenchmarkCase,
    ThresholdEvaluationResult,
)


class SimilarityThresholdCalibrator:
    """Sweeps candidate cosine similarity thresholds using existing ranked scores (dev-only selection)."""

    @staticmethod
    def evaluate_threshold(
        cases_by_id: dict[str, RetrievalBenchmarkCase],
        per_query_results: list[PerQueryEvaluationResult],
        min_similarity: float | None,
        k: int,
        split: BenchmarkSplit,
    ) -> ThresholdEvaluationResult:
        split_results = [r for r in per_query_results if r.split == split]
        if not split_results:
            return ThresholdEvaluationResult(
                min_similarity=min_similarity,
                k=k,
                split=split,
                precision_at_k=0.0,
                recall_at_k=0.0,
                f1_at_k=0.0,
                mrr=0.0,
                ndcg_at_k=0.0,
                hit_rate_at_k=0.0,
                empty_result_rate=0.0,
            )

        p_list: list[float] = []
        r_list: list[float] = []
        f1_list: list[float] = []
        mrr_list: list[float] = []
        ndcg_list: list[float] = []
        hit_list: list[float] = []
        empty_count = 0
        correct_abst = 0
        incorrect_abst = 0

        for pq in split_results:
            case = cases_by_id[pq.evaluation_id]
            filtered_items = [
                item
                for item in pq.ranked_items
                if min_similarity is None or item.similarity >= min_similarity
            ]
            ranked_ids = [item.source_id for item in filtered_items]
            if not ranked_ids:
                empty_count += 1
                if case.expected_empty_result:
                    correct_abst += 1
                else:
                    incorrect_abst += 1

            if not case.expected_empty_result:
                m = compute_query_metrics_at_k(ranked_ids, case.graded_relevance, k)
                p_list.append(m["precision_at_k"])
                r_list.append(m["recall_at_k"])
                f1_list.append(m["f1_at_k"])
                mrr_list.append(m["reciprocal_rank"])
                ndcg_list.append(m["ndcg_at_k"])
                hit_list.append(m["hit_rate_at_k"])

        denom = float(len(p_list)) if p_list else 1.0
        return ThresholdEvaluationResult(
            min_similarity=min_similarity,
            k=k,
            split=split,
            precision_at_k=round(sum(p_list) / denom, 6) if p_list else 0.0,
            recall_at_k=round(sum(r_list) / denom, 6) if r_list else 0.0,
            f1_at_k=round(sum(f1_list) / denom, 6) if f1_list else 0.0,
            mrr=round(sum(mrr_list) / denom, 6) if mrr_list else 0.0,
            ndcg_at_k=round(sum(ndcg_list) / denom, 6) if ndcg_list else 0.0,
            hit_rate_at_k=round(sum(hit_list) / denom, 6) if hit_list else 0.0,
            empty_result_rate=round(empty_count / float(len(split_results)), 6),
            correct_abstention_count=correct_abst,
            incorrect_abstention_count=incorrect_abst,
        )

    @classmethod
    def calibrate(
        cls,
        cases: list[RetrievalBenchmarkCase],
        per_query_results: list[PerQueryEvaluationResult],
        thresholds: list[float | None],
        k: int = 5,
    ) -> tuple[list[ThresholdEvaluationResult], float | None, ThresholdEvaluationResult | None]:
        """Sweep thresholds on dev split only, then evaluate the selected threshold once on held_out."""
        cases_by_id = {c.evaluation_id: c for c in cases}
        dev_sweep = [
            cls.evaluate_threshold(cases_by_id, per_query_results, thr, k=k, split="dev")
            for thr in thresholds
        ]
        if not dev_sweep:
            return [], None, None

        # Select dev threshold maximizing F1+nDCG while penalizing incorrect abstentions
        best = max(
            dev_sweep,
            key=lambda x: (
                -x.incorrect_abstention_count,
                round(x.f1_at_k + x.ndcg_at_k, 6),
                x.correct_abstention_count,
                1 if x.min_similarity is None else 0,
                -(x.min_similarity or 0.0),
            ),
        )
        selected = best.min_similarity
        has_held_out = any(r.split == "held_out" for r in per_query_results)
        held_out_eval = (
            cls.evaluate_threshold(cases_by_id, per_query_results, selected, k=k, split="held_out")
            if has_held_out
            else None
        )
        return dev_sweep, selected, held_out_eval
