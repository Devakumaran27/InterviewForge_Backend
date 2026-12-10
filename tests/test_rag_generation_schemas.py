"""Unit tests for Phase 5.7 RAG-grounded generation schemas."""

import pytest
from pydantic import ValidationError

from app.schemas.rag_generation import (
    CandidateQuestionLLMOutput,
    CandidateResourceLLMOutput,
    CandidateSafeGenerationResult,
    InternalGroundedLLMOutput,
    RAGGenerationConfiguration,
    RAGGenerationPurpose,
    RAGGenerationRequest,
)


def test_rag_generation_config_and_request_validation() -> None:
    cfg = RAGGenerationConfiguration(default_top_k=3, max_top_k=10)
    assert cfg.allow_ungrounded_fallback is False

    with pytest.raises(ValidationError, match="default_top_k"):
        RAGGenerationConfiguration(default_top_k=12, max_top_k=10)

    req = RAGGenerationRequest(query="  Explain PostgreSQL MVCC  ", domain="SQL & PostgreSQL")
    assert req.query == "Explain PostgreSQL MVCC"
    assert req.domain == "sql_postgresql"

    with pytest.raises(ValidationError):
        RAGGenerationRequest(query="ab")

    with pytest.raises(ValidationError):
        RAGGenerationRequest(query="Valid query", visibility="internal_assessment_only")  # type: ignore[call-arg]


def test_output_schemas_forbid_extra_fields_and_isolate_candidate_fields() -> None:
    with pytest.raises(ValidationError):
        InternalGroundedLLMOutput(
            status="grounded",
            answer="ok",
            source_ids=["S1"],
            extra_field="forbidden",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        CandidateResourceLLMOutput(
            status="grounded",
            guidance_summary="See S1",
            recommended_source_ids=["S1"],
            invented_url="https://evil.example.com",  # type: ignore[call-arg]
        )

    assert "reference_answer" not in CandidateSafeGenerationResult.model_fields
    assert "resolved_sources" not in CandidateSafeGenerationResult.model_fields
    assert set(CandidateQuestionLLMOutput.model_fields.keys()) == {
        "status",
        "prompt_summary",
        "claims",
        "source_ids",
        "insufficient_evidence_reason",
    }
    assert RAGGenerationPurpose.CANDIDATE_QUESTION.value == "candidate_question"
