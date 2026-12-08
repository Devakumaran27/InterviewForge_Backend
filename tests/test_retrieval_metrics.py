import math

import pytest

from app.ai.rag.evaluation.metrics import (
    compute_query_metrics_at_k,
    dcg_at_k,
    deduplicate_ranked_ids,
    f1_at_k,
    hit_rate_at_k,
    max_achievable_recall_at_k,
    ndcg_at_k,
    precision_at_k,
    precision_over_returned,
    recall_at_k,
    reciprocal_rank,
)


def test_perfect_and_irrelevant_retrieval_metrics() -> None:
    graded = {"q1": 2, "q2": 1}
    rel_set = {"q1", "q2"}

    # Perfect ranking: [q1, q2, q3] at K=3
    m_perf = compute_query_metrics_at_k(["q1", "q2", "q3"], graded, k=3)
    assert m_perf["precision_at_k"] == pytest.approx(2 / 3, abs=1e-6)
    assert m_perf["recall_at_k"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["reciprocal_rank"] == pytest.approx(1.0, abs=1e-6)
    assert m_perf["hit_rate_at_k"] == 1.0
    assert m_perf["ndcg_at_k"] == pytest.approx(1.0, abs=1e-6)

    # Completely irrelevant: [q4, q5, q6] at K=3
    m_bad = compute_query_metrics_at_k(["q4", "q5", "q6"], graded, k=3)
    assert m_bad["precision_at_k"] == 0.0
    assert m_bad["recall_at_k"] == 0.0
    assert m_bad["f1_at_k"] == 0.0
    assert m_bad["reciprocal_rank"] == 0.0
    assert m_bad["hit_rate_at_k"] == 0.0
    assert m_bad["ndcg_at_k"] == 0.0


def test_reciprocal_rank_positions_and_graded_ndcg_manual_math() -> None:
    graded = {"q1": 2, "q2": 1}
    rel_set = {"q1", "q2"}

    # First relevant at rank 2 (q2 with grade=1), then rank 3 (q1 with grade=2)
    ranked = ["x", "q2", "q1"]
    assert reciprocal_rank(ranked, rel_set, k=3) == pytest.approx(0.5, abs=1e-6)
    assert reciprocal_rank(["x", "y", "q1"], rel_set, k=3) == pytest.approx(1 / 3, abs=1e-6)

    # Manual DCG@3 = (2^1 - 1)/log2(3) + (2^2 - 1)/log2(4) = 1/log2(3) + 3/2
    expected_dcg = (1.0 / math.log2(3)) + (3.0 / math.log2(4))
    # Manual IDCG@3 = (2^2 - 1)/log2(2) + (2^1 - 1)/log2(3) = 3/1 + 1/log2(3)
    expected_idcg = 3.0 + (1.0 / math.log2(3))
    assert dcg_at_k(ranked, graded, 3) == pytest.approx(expected_dcg, abs=1e-6)
    assert ndcg_at_k(ranked, graded, 3) == pytest.approx(expected_dcg / expected_idcg, abs=1e-6)


def test_empty_no_relevant_duplicates_and_recall_ceiling() -> None:
    # Empty returned list
    assert precision_at_k([], {"q1"}, k=5) == 0.0
    assert precision_over_returned([], {"q1"}, k=5) == 0.0
    assert recall_at_k([], {"q1"}, k=5) == 0.0

    # Fewer than K returned results: fixed K=5 vs returned=2
    assert precision_at_k(["q1", "q2"], {"q1"}, k=5) == pytest.approx(0.2, abs=1e-6)
    assert precision_over_returned(["q1", "q2"], {"q1"}, k=5) == pytest.approx(0.5, abs=1e-6)

    # No relevant records in corpus -> recall is 0.0 (abstention tracked separately)
    assert recall_at_k(["q1"], set(), k=5) == 0.0
    assert max_achievable_recall_at_k(set(), k=5) == 0.0

    # More relevant records than K -> ceiling < 1.0
    many_rel = {"q1", "q2", "q3", "q4"}
    assert max_achievable_recall_at_k(many_rel, k=2) == pytest.approx(0.5, abs=1e-6)
    assert f1_at_k(1.0, 0.5) == pytest.approx(2 / 3, abs=1e-6)
    assert hit_rate_at_k(["x", "q2"], many_rel, k=2) == 1.0

    # Deduplication and excluded IDs
    deduped, dups = deduplicate_ranked_ids(["q1", "q1", "q_excl", "q2"], excluded_ids={"q_excl"})
    assert deduped == ["q1", "q2"]
    assert dups == 2
