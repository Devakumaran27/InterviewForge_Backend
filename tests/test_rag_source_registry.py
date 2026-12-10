"""Unit tests for GroundingSourceRegistry."""

import pytest

from app.ai.rag.generation import GroundingSourceRegistry, RAGContextValidationError
from app.schemas.rag_generation import GroundingSource


def _make_source(alias: str = "S1", record_id: str = "qb_001") -> GroundingSource:
    return GroundingSource(
        alias=alias,
        source_record_id=record_id,
        document_id=f"doc_{record_id}",
        chunk_id=f"chk_{record_id}",
        document_type="question_document",
        visibility="internal_assessment_only",
        similarity=0.88,
        content_hash="a" * 64,
        review_status="requires_human_review",
        title="Sample Title",
    )


def test_source_registry_registers_and_rejects_duplicates() -> None:
    reg = GroundingSourceRegistry()
    s1 = _make_source("S1", "qb_001")
    reg.register_included(s1)
    assert reg.is_included("S1") is True
    assert reg.get("S1") == s1

    with pytest.raises(RAGContextValidationError, match="Duplicate source alias"):
        reg.register_included(_make_source("S1", "qb_002"))

    with pytest.raises(RAGContextValidationError, match="Duplicate source_record_id"):
        reg.register_included(_make_source("S2", "qb_001"))

    reg.mark_dropped_alias("S3")
    reg.mark_restricted_alias("S4")
    assert reg.is_dropped("S3") is True
    assert reg.is_restricted("S4") is True
