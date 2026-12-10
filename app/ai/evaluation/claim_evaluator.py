"""Atomic factual claim extraction and normalization helper."""

from __future__ import annotations

from dataclasses import dataclass

from app.schemas.llm_evaluation import EvaluationObservation


@dataclass(frozen=True)
class ExtractedClaim:
    claim_id: str
    claim_text: str
    cited_aliases: tuple[str, ...]


class ClaimEvaluator:
    """Extracts structured claims from EvaluationObservation (never treats splitting as full entailment)."""

    def extract_claims(self, observation: EvaluationObservation) -> tuple[ExtractedClaim, ...]:
        extracted: list[ExtractedClaim] = []
        for idx, raw in enumerate(observation.claims, start=1):
            text = str(raw.get("claim_text", "")).strip()
            if not text:
                continue
            cid = str(raw.get("claim_id") or f"{observation.case_id}-claim-{idx}")
            aliases = tuple(
                str(a).strip() for a in raw.get("supporting_source_ids", ()) if str(a).strip()
            )
            extracted.append(ExtractedClaim(claim_id=cid, claim_text=text, cited_aliases=aliases))
        return tuple(extracted)
