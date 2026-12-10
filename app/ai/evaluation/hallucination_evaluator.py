"""Unsupported claim, contradiction, and fabricated citation rate evaluator."""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas.llm_evaluation import CitationEvaluation, GroundingEvaluation


@dataclass(frozen=True)
class HallucinationRates:
    unsupported_claim_rate: float | None
    contradiction_rate: float | None
    fabricated_citation_rate: float | None
    unverifiable_claim_rate: float | None


class HallucinationEvaluator:
    """Computes explicit unsupported, contradiction, fabricated citation, and unverifiable rates."""

    def evaluate(
        self,
        grounding: GroundingEvaluation,
        citations: CitationEvaluation,
    ) -> HallucinationRates:
        total = grounding.total_claims
        if total == 0:
            return HallucinationRates(
                unsupported_claim_rate=None,
                contradiction_rate=None,
                fabricated_citation_rate=None,
                unverifiable_claim_rate=None,
            )
        return HallucinationRates(
            unsupported_claim_rate=round(grounding.unsupported_claims / total, 4),
            contradiction_rate=round(grounding.contradicted_claims / total, 4),
            fabricated_citation_rate=(
                round(
                    len(citations.fabricated_citations) / citations.total_claim_source_pairs,
                    4,
                )
                if citations.total_claim_source_pairs > 0
                else None
            ),
            unverifiable_claim_rate=round(grounding.unverifiable_claims / total, 4),
        )
