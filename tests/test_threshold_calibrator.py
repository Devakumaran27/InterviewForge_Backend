from app.ai.rag.evaluation.threshold_calibrator import SimilarityThresholdCalibrator
from app.schemas.retrieval import RetrievalFilters
from app.schemas.retrieval_evaluation import (
    PerQueryEvaluationResult,
    RankedRetrievalItem,
    RetrievalBenchmarkCase,
)


def _case(eid: str, split: str, rel_id: str | None) -> RetrievalBenchmarkCase:
    return RetrievalBenchmarkCase(
        evaluation_id=eid,
        query_text=f"Synthetic evaluation query for {eid}",
        retrieval_purpose="candidate_question",
        query_category="python",
        expected_relevant_ids=[rel_id] if rel_id else [],
        graded_relevance={rel_id: 2} if rel_id else {},
        metadata_filters=RetrievalFilters(top_k=5),
        expected_empty_result=(rel_id is None),
        split=split,  # type: ignore[arg-type]
        relevance_justification={rel_id: "Matches query."} if rel_id else {},
    )


def _pq(eid: str, split: str, expected_empty: bool, items: list[tuple[str, float, int]]) -> PerQueryEvaluationResult:
    return PerQueryEvaluationResult(
        evaluation_id=eid,
        split=split,  # type: ignore[arg-type]
        query_category="python",
        retrieval_purpose="candidate_question",
        expected_empty_result=expected_empty,
        returned_count=len(items),
        relevant_count=0 if expected_empty else 1,
        ranked_items=[
            RankedRetrievalItem(
                rank=idx,
                source_id=sid,
                similarity=sim,
                skill="python",
                domain="python",
                difficulty="medium",
                relevance_grade=grade,
            )
            for idx, (sid, sim, grade) in enumerate(items, start=1)
        ],
    )


def test_threshold_selection_uses_dev_only_and_evaluates_held_out_once() -> None:
    cases = [
        _case("dev_rel", "dev", "q_good"),
        _case("dev_ood", "dev", None),
        _case("ho_rel", "held_out", "q_ho"),
    ]
    pqs = [
        # Relevant item at sim=0.72, noise at 0.55 -> 0.65/0.70 filters noise without dropping q_good
        _pq("dev_rel", "dev", False, [("q_good", 0.72, 2), ("q_noise", 0.55, 0)]),
        # OOD noise at 0.52 -> threshold >= 0.60 achieves correct abstention!
        _pq("dev_ood", "dev", True, [("q_ood_noise", 0.52, 0)]),
        # Held-out relevant item at 0.58 (would drop under dev-selected threshold; proves no held-out tuning!)
        _pq("ho_rel", "held_out", False, [("q_ho", 0.58, 2)]),
    ]
    sweep, selected, held_out = SimilarityThresholdCalibrator.calibrate(
        cases=cases,
        per_query_results=pqs,
        thresholds=[None, 0.50, 0.60, 0.70, 0.80],
        k=5,
    )
    assert len(sweep) == 5
    # On dev: 0.60 and 0.70 both filter out q_noise (0.55) and q_ood_noise (0.52) with 0 incorrect abstentions
    assert selected in (0.60, 0.70)
    assert held_out is not None
    assert held_out.split == "held_out"
    assert held_out.incorrect_abstention_count == 1
