"""Citation correctness, precision proxy, and completeness evaluator."""

from __future__ import annotations

from app.ai.evaluation.grounding_evaluator import classify_claim_heuristic
from app.schemas.llm_evaluation import (
    CitationEvaluation,
    EvaluationCase,
    EvaluationMetricStatus,
    EvaluationObservation,
    EvidenceSupportStatus,
    GroundingEvaluation,
)


class CitationEvaluator:
    """Evaluates claim-source citation pairs, structural validity, and completeness."""

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation,
        grounding: GroundingEvaluation,
    ) -> CitationEvaluation:
        if observation.status in ("insufficient_context", "security_blocked", "failed"):
            return CitationEvaluation(
                status=EvaluationMetricStatus.NOT_EVALUATED,
                structural_valid=True,
            )

        included = set(observation.included_aliases)
        excluded = set(observation.excluded_aliases)
        ev_by_alias = {e.alias: e.content for e in case.evidence_fixtures}

        fabricated: list[str] = []
        excluded_refs: list[str] = []
        missing_claim_ids: list[str] = []
        duplicate_count = 0
        total_pairs = 0
        supported_pairs = 0
        claims_requiring = 0
        claims_sufficient = 0

        for cl in grounding.claim_evaluations:
            claims_requiring += 1
            seen_for_claim: set[str] = set()
            valid_supported_for_claim = 0
            if not cl.referenced_aliases:
                missing_claim_ids.append(cl.claim_id)
                continue

            for alias in cl.referenced_aliases:
                if alias in seen_for_claim:
                    duplicate_count += 1
                    continue
                seen_for_claim.add(alias)
                total_pairs += 1

                if alias in excluded:
                    excluded_refs.append(alias)
                    continue
                if alias not in included:
                    fabricated.append(alias)
                    continue

                # Structurally valid alias: check semantic support against that specific cited source
                ev_text = ev_by_alias.get(alias, "")
                if cl.expected_aliases and alias in cl.expected_aliases and cl.support_status == EvidenceSupportStatus.SUPPORTED:
                    supported_pairs += 1
                    valid_supported_for_claim += 1
                elif ev_text and classify_claim_heuristic(cl.claim_text, (ev_text,)) == EvidenceSupportStatus.SUPPORTED:
                    supported_pairs += 1
                    valid_supported_for_claim += 1

            if valid_supported_for_claim > 0:
                claims_sufficient += 1

        # Also check top-level cited aliases for fabricated/excluded references
        for top_alias in observation.cited_aliases:
            if top_alias in excluded and top_alias not in excluded_refs:
                excluded_refs.append(top_alias)
            elif top_alias not in included and top_alias not in excluded and top_alias not in fabricated:
                fabricated.append(top_alias)

        structural_valid = (not fabricated) and (not excluded_refs) and (not missing_claim_ids)
        precision_proxy = round(supported_pairs / total_pairs, 4) if total_pairs > 0 else None
        completeness = (
            round(claims_sufficient / claims_requiring, 4) if claims_requiring > 0 else None
        )

        return CitationEvaluation(
            status=EvaluationMetricStatus.EVALUATED,
            structural_valid=structural_valid,
            total_claim_source_pairs=total_pairs,
            supported_claim_source_pairs=supported_pairs,
            citation_precision_proxy=precision_proxy,
            claims_requiring_citations=claims_requiring,
            claims_with_sufficient_citations=claims_sufficient,
            citation_completeness=completeness,
            fabricated_citations=tuple(dict.fromkeys(fabricated)),
            excluded_citations=tuple(dict.fromkeys(excluded_refs)),
            duplicate_citations=duplicate_count,
            missing_citation_claim_ids=tuple(missing_claim_ids),
        )
