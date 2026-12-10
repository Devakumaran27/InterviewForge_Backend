"""Regression tests for stable per-request S1..Sn source alias allocation."""

from __future__ import annotations

import pytest

from app.ai.rag.generation.context_projector import GroundedContextProjector, ProjectedBlock
from app.ai.rag.generation.exceptions import RAGContextValidationError, RAGGroundingValidationError
from app.ai.rag.generation.grounding_validator import GroundingValidator
from app.schemas.rag_generation import (
    CandidateQuestionLLMOutput,
    GroundedClaim,
    RAGGenerationPurpose,
)


def _blk(record_id: str, sim: float) -> ProjectedBlock:
    return ProjectedBlock(
        source_record_id=record_id,
        document_id=f"doc-{record_id}",
        chunk_id=f"chk-{record_id}",
        document_type="question_document",
        visibility="candidate_safe",
        similarity=sim,
        review_status="verified_open_source",
        title=f"Title {record_id}",
        approved_url=None,
        content_hash="a" * 64,
        block_body=f"Content for {record_id}",
        safe_metadata={"skill": "Python"},
    )


def test_removing_s2_does_not_reassign_s3_to_s2() -> None:
    projector = GroundedContextProjector()
    assigned = projector.assign_stable_aliases([_blk("q01", 0.95), _blk("q02", 0.90), _blk("q03", 0.85)])
    assert [b.source_alias for b in assigned] == ["S1", "S2", "S3"]

    safe_blocks = [assigned[0], assigned[2]]
    excluded = [assigned[1]]

    ctx, registry = projector.build_context(
        safe_blocks,
        purpose=RAGGenerationPurpose.CANDIDATE_QUESTION,
        token_budget=4000,
        prompt_version="1.1.0",
        excluded_blocks=excluded,
        request_id="req-alias-1",
    )
    assert [s.alias for s in ctx.included_sources] == ["S1", "S3"]
    assert ctx.included_sources[1].source_record_id == "q03"
    assert registry.is_excluded("S2") is True
    assert registry.is_included("S3") is True
    assert registry.initial_aliases() == ("S2", "S1", "S3")

    # Citing excluded S2 must fail grounding validation
    gv = GroundingValidator()
    bad_output = CandidateQuestionLLMOutput(
        status="grounded",
        prompt_summary="Summary citing excluded S2",
        claims=(GroundedClaim(claim_text="Claim", supporting_source_ids=("S2",)),),
        source_ids=("S2",),
    )
    with pytest.raises(RAGGroundingValidationError, match="security-excluded"):
        gv.validate(bad_output, registry=registry, purpose=RAGGenerationPurpose.CANDIDATE_QUESTION)

    # Re-registering excluded alias into registry must fail
    with pytest.raises(RAGContextValidationError):
        registry.register_included(ctx.included_sources[0].model_copy(update={"alias": "S2", "source_record_id": "q02"}))
