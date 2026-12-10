"""Unit tests for GroundingValidator (fabricated, dropped, restricted, and duplicate citations)."""

import pytest

from app.ai.rag.generation import (
    GroundingSourceRegistry,
    GroundingValidator,
    RAGGroundingValidationError,
)
from app.schemas.rag_generation import (
    CandidateResourceLLMOutput,
    GroundedClaim,
    GroundingSource,
    InternalGroundedLLMOutput,
    RAGGenerationPurpose,
)


def _registry() -> GroundingSourceRegistry:
    reg = GroundingSourceRegistry()
    reg.register_included(
        GroundingSource(
            alias="S1",
            source_record_id="res_001",
            document_id="doc_res_001",
            chunk_id="chk_res_001",
            document_type="resource_document",
            visibility="candidate_safe",
            similarity=0.91,
            content_hash="b" * 64,
            review_status="requires_human_review",
            title="PostgreSQL Docs",
            approved_url="https://www.postgresql.org/docs/",
        )
    )
    reg.mark_dropped_alias("S2")
    reg.mark_restricted_alias("S3")
    return reg


def test_grounding_validator_accepts_valid_and_deduplicates() -> None:
    validator = GroundingValidator()
    out = CandidateResourceLLMOutput(
        status="grounded",
        guidance_summary="Review PostgreSQL docs.",
        recommended_source_ids=["S1", "S1"],
        claims=[GroundedClaim(claim_text="Covers MVCC.", supporting_source_ids=["S1"])],
    )
    res = validator.validate(
        out,
        registry=_registry(),
        purpose=RAGGenerationPurpose.CANDIDATE_RESOURCE,
    )
    assert res.is_valid is True
    assert res.validated_source_ids == ("S1",)
    assert res.duplicate_citations_removed == 2


@pytest.mark.parametrize(
    "bad_ref",
    ["S99", "S2", "S3"],
)
def test_grounding_validator_rejects_fabricated_dropped_and_restricted(bad_ref: str) -> None:
    validator = GroundingValidator()
    out = CandidateResourceLLMOutput(
        status="grounded",
        guidance_summary="Test",
        recommended_source_ids=[bad_ref],
    )
    with pytest.raises(RAGGroundingValidationError):
        validator.validate(
            out,
            registry=_registry(),
            purpose=RAGGenerationPurpose.CANDIDATE_RESOURCE,
        )


def test_grounding_validator_requires_citations_when_grounded() -> None:
    validator = GroundingValidator()
    out = InternalGroundedLLMOutput(
        status="grounded",
        answer="Unsupported claim.",
        source_ids=[],
    )
    with pytest.raises(RAGGroundingValidationError, match="at least one valid"):
        validator.validate(
            out,
            registry=_registry(),
            purpose=RAGGenerationPurpose.INTERNAL_ASSESSMENT,
            require_sources=True,
        )
