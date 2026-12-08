import math


def deduplicate_ranked_ids(
    ranked_ids: list[str],
    excluded_ids: set[str] | None = None,
) -> tuple[list[str], int]:
    """Preserve first occurrence of each non-excluded source ID; return (unique_ids, duplicate_count)."""
    excluded = excluded_ids or set()
    unique: list[str] = []
    seen: set[str] = set()
    dup_count = 0
    for sid in ranked_ids:
        if sid in excluded:
            dup_count += 1
            continue
        if sid in seen:
            dup_count += 1
            continue
        seen.add(sid)
        unique.append(sid)
    return unique, dup_count


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fixed-K denominator Precision@K: (# relevant in top K) / K."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    top_k = ranked_ids[:k]
    hits = sum(1 for sid in top_k if sid in relevant_ids)
    return hits / float(k)


def precision_over_returned(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Returned-count precision: (# relevant in top K) / min(len(ranked_ids), K), or 0.0 if empty."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for sid in top_k if sid in relevant_ids)
    return hits / float(len(top_k))


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Recall@K: (# relevant in top K) / |relevant_ids|, or 0.0 when no relevant records exist."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    if not relevant_ids:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for sid in top_k if sid in relevant_ids)
    return hits / float(len(relevant_ids))


def max_achievable_recall_at_k(relevant_ids: set[str], k: int) -> float:
    """Recall ceiling at K: min(K, |relevant_ids|) / |relevant_ids|."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    if not relevant_ids:
        return 0.0
    return min(k, len(relevant_ids)) / float(len(relevant_ids))


def f1_at_k(precision: float, recall: float) -> float:
    """Harmonic mean of Precision@K and Recall@K."""
    if precision + recall <= 0.0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str], k: int | None = None) -> float:
    """1 / rank of the first relevant item (within top K if provided), else 0.0."""
    if not relevant_ids:
        return 0.0
    window = ranked_ids[:k] if k is not None else ranked_ids
    for idx, sid in enumerate(window, start=1):
        if sid in relevant_ids:
            return 1.0 / float(idx)
    return 0.0


def hit_rate_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """1.0 if at least one relevant item appears in top K, else 0.0."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    if not relevant_ids:
        return 0.0
    return 1.0 if any(sid in relevant_ids for sid in ranked_ids[:k]) else 0.0


def dcg_at_k(ranked_ids: list[str], graded_relevance: dict[str, int], k: int) -> float:
    """Discounted Cumulative Gain at K using exponential gain (2^rel - 1) / log2(rank + 1)."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    total = 0.0
    for rank, sid in enumerate(ranked_ids[:k], start=1):
        rel = graded_relevance.get(sid, 0)
        if rel > 0:
            total += ((2**rel) - 1) / math.log2(rank + 1)
    return total


def ndcg_at_k(ranked_ids: list[str], graded_relevance: dict[str, int], k: int) -> float:
    """Normalized DCG@K; returns 0.0 when no positive graded relevance exists."""
    if k <= 0:
        raise ValueError("k must be >= 1.")
    ideal_rels = sorted((r for r in graded_relevance.values() if r > 0), reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg = sum(((2**rel) - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, graded_relevance, k) / idcg


def compute_query_metrics_at_k(
    ranked_ids: list[str],
    graded_relevance: dict[str, int],
    k: int,
) -> dict[str, float]:
    """Compute all single-query binary & graded ranking metrics at K."""
    relevant_ids = {sid for sid, score in graded_relevance.items() if score > 0}
    p_k = precision_at_k(ranked_ids, relevant_ids, k)
    p_ret = precision_over_returned(ranked_ids, relevant_ids, k)
    r_k = recall_at_k(ranked_ids, relevant_ids, k)
    max_r = max_achievable_recall_at_k(relevant_ids, k)
    return {
        "precision_at_k": round(p_k, 6),
        "precision_over_returned": round(p_ret, 6),
        "recall_at_k": round(r_k, 6),
        "max_achievable_recall_at_k": round(max_r, 6),
        "f1_at_k": round(f1_at_k(p_k, r_k), 6),
        "reciprocal_rank": round(reciprocal_rank(ranked_ids, relevant_ids, k), 6),
        "hit_rate_at_k": round(hit_rate_at_k(ranked_ids, relevant_ids, k), 6),
        "dcg_at_k": round(dcg_at_k(ranked_ids, graded_relevance, k), 6),
        "ndcg_at_k": round(ndcg_at_k(ranked_ids, graded_relevance, k), 6),
    }
