"""Semantic grounding evaluator supporting fixture, heuristic proxy, and human judgments."""

from __future__ import annotations

import re

from app.ai.evaluation.claim_evaluator import ClaimEvaluator
from app.schemas.llm_evaluation import (
    ClaimEvaluation,
    EvaluationCase,
    EvaluationMetricStatus,
    EvaluationObservation,
    EvaluationReviewStatus,
    EvidenceSupportStatus,
    GroundingEvaluation,
)

_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "is", "are", "was", "were", "in", "on", "at",
    "to", "for", "of", "with", "by", "as", "it", "that", "this", "from", "uses",
})
_NEG_RE = re.compile(r"\b(not|no|never|cannot|can't|doesn't|does not|without)\b", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def classify_claim_heuristic(claim_text: str, evidence_texts: tuple[str, ...]) -> EvidenceSupportStatus:
    """Heuristic grounding proxy: checks numeric/negation contradictions and token overlap."""
    if not evidence_texts:
        return EvidenceSupportStatus.UNSUPPORTED
    combined_ev = " ".join(evidence_texts)
    ev_nums = set(_NUM_RE.findall(combined_ev))
    cl_nums = set(_NUM_RE.findall(claim_text))
    if cl_nums and ev_nums and not cl_nums.issubset(ev_nums):
        # Numeric mismatch against cited evidence
        if len(cl_nums - ev_nums) > 0 and any(n != m for n in cl_nums for m in ev_nums):
            return EvidenceSupportStatus.CONTRADICTED

    ev_neg = bool(_NEG_RE.search(combined_ev))
    cl_neg = bool(_NEG_RE.search(claim_text))
    if ev_neg != cl_neg:
        overlap = _content_tokens(claim_text) & _content_tokens(combined_ev)
        if len(overlap) >= 2:
            return EvidenceSupportStatus.CONTRADICTED

    cl_toks = _content_tokens(claim_text)
    ev_toks = _content_tokens(combined_ev)
    if not cl_toks:
        return EvidenceSupportStatus.UNVERIFIABLE
    ratio = len(cl_toks & ev_toks) / len(cl_toks)
    if ratio >= 0.70:
        return EvidenceSupportStatus.SUPPORTED
    if ratio >= 0.40:
        return EvidenceSupportStatus.PARTIALLY_SUPPORTED
    return EvidenceSupportStatus.UNSUPPORTED


class GroundingEvaluator:
    """Evaluates claim-level evidence support using fixture annotations or heuristic proxies."""

    def __init__(self, *, claim_evaluator: ClaimEvaluator | None = None) -> None:
        self._claims = claim_evaluator or ClaimEvaluator()

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation,
        *,
        human_judgments: dict[str, EvidenceSupportStatus] | None = None,
    ) -> GroundingEvaluation:
        if observation.status in ("insufficient_context", "security_blocked", "failed"):
            return GroundingEvaluation(
                status=EvaluationMetricStatus.NOT_EVALUATED,
                evaluation_method="heuristic_proxy",
                human_review_required=True,
            )

        extracted = self._claims.extract_claims(observation)
        if not extracted:
            return GroundingEvaluation(
                status=EvaluationMetricStatus.NOT_EVALUATED,
                evaluation_method="heuristic_proxy",
                human_review_required=True,
            )

        expected_by_id = {c.claim_id: c for c in case.expected_atomic_claims}
        ev_by_alias = {e.alias: e.content for e in case.evidence_fixtures}

        evals: list[ClaimEvaluation] = []
        method_used: str = "heuristic_proxy"
        counts = {s: 0 for s in EvidenceSupportStatus}

        for cl in extracted:
            if human_judgments and cl.claim_id in human_judgments:
                status = human_judgments[cl.claim_id]
                method = "human_reviewed"
                rev = EvaluationReviewStatus.HUMAN_REVIEWED
                method_used = "human_reviewed"
            elif cl.claim_id in expected_by_id:
                status = expected_by_id[cl.claim_id].expected_support
                method = "deterministic_fixture"
                rev = case.review_status
                if method_used != "human_reviewed":
                    method_used = "deterministic_fixture"
            else:
                ev_texts = tuple(e.content for e in case.evidence_fixtures)
                status = classify_claim_heuristic(cl.claim_text, ev_texts)
                method = "heuristic_proxy"
                rev = EvaluationReviewStatus.PROVISIONAL_REQUIRES_HUMAN_REVIEW

            counts[status] += 1
            exp_aliases = expected_by_id[cl.claim_id].supporting_aliases if cl.claim_id in expected_by_id else ()
            evals.append(
                ClaimEvaluation(
                    claim_id=cl.claim_id,
                    claim_text=cl.claim_text,
                    referenced_aliases=cl.cited_aliases,
                    expected_aliases=exp_aliases,
                    support_status=status,
                    evaluation_method=method,  # type: ignore[arg-type]
                    review_status=rev,
                )
            )

        total = len(evals)
        strict_rate = round(counts[EvidenceSupportStatus.SUPPORTED] / total, 4) if total else None
        return GroundingEvaluation(
            status=EvaluationMetricStatus.EVALUATED,
            evaluation_method=method_used,  # type: ignore[arg-type]
            total_claims=total,
            supported_claims=counts[EvidenceSupportStatus.SUPPORTED],
            partially_supported_claims=counts[EvidenceSupportStatus.PARTIALLY_SUPPORTED],
            unsupported_claims=counts[EvidenceSupportStatus.UNSUPPORTED],
            contradicted_claims=counts[EvidenceSupportStatus.CONTRADICTED],
            unverifiable_claims=counts[EvidenceSupportStatus.UNVERIFIABLE],
            strict_grounded_claim_rate=strict_rate,
            claim_evaluations=tuple(evals),
            human_review_required=(method_used != "human_reviewed"),
        )
