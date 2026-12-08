import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.ai.rag.rag_ingestion import RAGIngestionPipeline
from app.schemas.ingestion import IngestionConfiguration


def test_dataset_fingerprint_determinism_and_invalidation(tmp_path: Path) -> None:
    p1 = RAGIngestionPipeline(IngestionConfiguration())
    fp1 = p1.compute_dataset_fingerprint()
    fp2 = p1.compute_dataset_fingerprint()
    assert fp1.fingerprint_sha256 == fp2.fingerprint_sha256
    assert len(fp1.file_hashes) == 8

    # Different embedding dimensions -> different fingerprint
    p_other = RAGIngestionPipeline(IngestionConfiguration(embedding_dimensions=512))
    fp_other = p_other.compute_dataset_fingerprint()
    assert fp_other.fingerprint_sha256 != fp1.fingerprint_sha256


def test_load_and_validate_inputs_excludes_evaluation_and_preserves_visibility() -> None:
    pipeline = RAGIngestionPipeline(IngestionConfiguration())
    bundle = pipeline.load_and_validate_inputs()

    assert len(bundle["job_descriptions"]) == 10
    assert len(bundle["questions"]) == 100
    assert len(bundle["rubrics"]) == 100
    assert len(bundle["learning_resources"]) == 30
    assert len(bundle["documents"]) == 130
    assert len(bundle["chunks"]) == 130

    assert all(not c["source_record_id"].startswith("eval_") for c in bundle["chunks"])
    q_chunks = [c for c in bundle["chunks"] if c["document_type"] == "question_document"]
    assert all(c["visibility"] == "internal_assessment_only" for c in q_chunks)


def test_plan_accounts_for_existing_db_embeddings() -> None:
    pipeline = RAGIngestionPipeline(IngestionConfiguration(batch_size=16, max_retries=3))
    bundle = pipeline.load_and_validate_inputs()
    fp = pipeline.compute_dataset_fingerprint()

    existing_hashes = {c["chunk_id"]: c["embedding_text_hash"] for c in bundle["chunks"][:100]}
    plan, needed = pipeline.build_plan(bundle, fp, existing_db_hashes=existing_hashes)

    assert plan.existing_db_embeddings == 100
    assert plan.chunks_requiring_generation == 30
    assert len(needed) == 30
    assert plan.planned_initial_batch_requests == 2
    assert plan.max_permitted_retry_requests == 6


def test_bundle_transaction_order_and_rollback() -> None:
    call_order: list[str] = []

    class _FakeTx:
        async def __aenter__(self):
            call_order.append("tx_begin")
            return self

        async def __aexit__(self, exc_type, exc, tb):
            call_order.append("tx_rollback" if exc_type else "tx_commit")

    class _FakeConn:
        def transaction(self):
            return _FakeTx()

    pipeline = RAGIngestionPipeline(IngestionConfiguration())
    bundle = pipeline.load_and_validate_inputs()
    # Use small subset to test FK order
    mini_bundle = {
        "job_descriptions": bundle["job_descriptions"][:1],
        "questions": bundle["questions"][:1],
        "rubrics": bundle["rubrics"][:1],
        "learning_resources": bundle["learning_resources"][:1],
        "documents": bundle["documents"][:1],
        "chunks": bundle["chunks"][:1],
    }

    with (
        patch("app.ai.rag.rag_ingestion.CatalogRepository.upsert_job_description", new=AsyncMock(side_effect=lambda *a: call_order.append("jd"))),
        patch("app.ai.rag.rag_ingestion.CatalogRepository.upsert_question", new=AsyncMock(side_effect=lambda *a: call_order.append("q"))),
        patch("app.ai.rag.rag_ingestion.CatalogRepository.upsert_rubric", new=AsyncMock(side_effect=lambda *a: call_order.append("rubric"))),
        patch("app.ai.rag.rag_ingestion.CatalogRepository.upsert_learning_resource", new=AsyncMock(side_effect=lambda *a: call_order.append("res"))),
        patch("app.ai.rag.rag_ingestion.RAGStorageRepository.upsert_document", new=AsyncMock(side_effect=lambda *a: call_order.append("doc"))),
        patch("app.ai.rag.rag_ingestion.RAGStorageRepository.upsert_chunk", new=AsyncMock(side_effect=lambda *a: call_order.append("chunk"))),
        patch("app.ai.rag.rag_ingestion.VectorStore.upsert_embedding", new=AsyncMock(side_effect=RuntimeError("FK failure"))),
    ):
        with pytest.raises(RuntimeError, match="FK failure"):
            asyncio.run(pipeline.ingest_bundle_in_transaction(_FakeConn(), mini_bundle, [object()]))  # type: ignore[list-item]

    assert call_order == ["tx_begin", "jd", "q", "rubric", "res", "doc", "chunk", "tx_rollback"]
