"""Deterministic structural citation and visibility validator for grounded outputs."""

from __future__ import annotations

from app.ai.rag.generation.exceptions import RAGGroundingValidationError
from app.ai.rag.generation.source_registry import GroundingSourceRegistry
from app.schemas.rag_generation import (
    CandidateQuestionLLMOutput,
    CandidateResourceLLMOutput,
    GroundingValidationResult,
    InternalGroundedLLMOutput,
    RAGGenerationPurpose,
)

GroundedOutputUnion = (
    InternalGroundedLLMOutput | CandidateQuestionLLMOutput | CandidateResourceLLMOutput
)


class GroundingValidator:
    """Validates structural source citations against GroundingSourceRegistry.

    Note: Structural citation validity verifies that cited aliases exist, were
    included in the final prompt, and satisfy purpose visibility. It does NOT
    establish semantic entailment or factual accuracy.
    """

    def validate(
        self,
        output: GroundedOutputUnion,
        *,
        registry: GroundingSourceRegistry,
        purpose: RAGGenerationPurpose,
        require_sources: bool = True,
        max_source_references: int = 10,
    ) -> GroundingValidationResult:
        raw_top_refs = (
            output.recommended_source_ids
            if isinstance(output, CandidateResourceLLMOutput)
            else output.source_ids
        )
        all_raw_refs = list(raw_top_refs)
        for claim in output.claims:
            all_raw_refs.extend(claim.supporting_source_ids)

        deduped: list[str] = []
        duplicate_count = 0
        for ref in all_raw_refs:
            cleaned = ref.strip()
            if cleaned in deduped:
                duplicate_count += 1
            elif cleaned:
                deduped.append(cleaned)

        if len(deduped) > max_source_references:
            raise RAGGroundingValidationError(
                f"Cited source count ({len(deduped)}) exceeds max_source_references ({max_source_references})."
            )

        valid_ids: list[str] = []
        invalid_ids: list[str] = []
        dropped_ids: list[str] = []
        restricted_ids: list[str] = []
        errors: list[str] = []

        for alias in deduped:
            if registry.is_restricted(alias):
                restricted_ids.append(alias)
                errors.append(f"Citation '{alias}' references a restricted source.")
                continue
            if registry.is_excluded(alias):
                restricted_ids.append(alias)
                errors.append(f"Citation '{alias}' references a security-excluded source.")
                continue
            if registry.is_dropped(alias):
                dropped_ids.append(alias)
                errors.append(f"Citation '{alias}' references a dropped context block.")
                continue
            src = registry.get(alias)
            if src is None:
                invalid_ids.append(alias)
                errors.append(f"Citation '{alias}' is fabricated or unknown.")
                continue

            if purpose == RAGGenerationPurpose.CANDIDATE_RESOURCE and (
                src.visibility != "candidate_safe"
                or src.document_type != "resource_document"
            ):
                restricted_ids.append(alias)
                errors.append(f"Citation '{alias}' violates candidate_resource visibility.")
                continue
            if (
                purpose == RAGGenerationPurpose.CANDIDATE_QUESTION
                and src.document_type != "question_document"
            ):
                restricted_ids.append(alias)
                errors.append(f"Citation '{alias}' violates candidate_question type.")
                continue

            valid_ids.append(alias)

        if output.status == "grounded" and require_sources and not valid_ids and not errors:
            errors.append("Grounded response must cite at least one valid included source.")

        if errors:
            raise RAGGroundingValidationError("; ".join(errors))

        return GroundingValidationResult(
            is_valid=True,
            validated_source_ids=tuple(valid_ids),
            invalid_source_ids=tuple(invalid_ids),
            dropped_source_ids_referenced=tuple(dropped_ids),
            restricted_source_ids_referenced=tuple(restricted_ids),
            duplicate_citations_removed=duplicate_count,
        )
