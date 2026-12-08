import json
from pathlib import Path

import pytest

from app.ai.rag.chunking import compute_sha256
from app.ai.rag.embeddings.checkpoint_manager import (
    CheckpointManager,
    SingleWriterLockError,
)
from app.schemas.embedding import EmbeddingRecord


def _sample_chunk(idx: int = 1, review_status: str = "requires_human_review", text: str | None = None) -> dict:
    emb_text = text or f"Domain: python | Skill: python | Difficulty: easy\nQuestion: Q{idx}?"
    chash = compute_sha256(emb_text)
    return {
        "chunk_id": f"doc_q_{idx:03d}_c000",
        "document_id": f"doc_q_{idx:03d}",
        "source_record_id": f"q_{idx:03d}",
        "document_type": "question_document",
        "chunk_index": 0,
        "total_chunks": 1,
        "content": emb_text,
        "embedding_text": emb_text,
        "token_count": 10,
        "token_count_method": "heuristic_subword_bpe_regex_v1",
        "char_start": 0,
        "char_end": len(emb_text),
        "injected_context_prefix": "",
        "domain": "python",
        "skill": "python",
        "difficulty": "easy",
        "role_tags": ["Python Developer"],
        "source": {
            "source_file": "data/processed/mvp_questions.json",
            "source_name": "Test",
            "source_url": "https://docs.python.org",
            "license": "MIT",
            "attribution": "Test",
        },
        "review_status": review_status,
        "visibility": "internal_assessment_only",
        "contains_reference_answer": True,
        "content_hash": chash,
        "embedding_text_hash": chash,
        "parent_document_hash": chash,
        "chunking_strategy": "atomic_record",
        "schema_version": "1.0.0",
    }


def _sample_emb_record(chunk: dict) -> EmbeddingRecord:
    return EmbeddingRecord(
        chunk_id=chunk["chunk_id"],
        document_id=chunk["document_id"],
        source_record_id=chunk["source_record_id"],
        embedding_text_hash=chunk["embedding_text_hash"],
        embedding=[1.0] + [0.0] * 767,
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=768,
        task_type="RETRIEVAL_DOCUMENT",
        token_count=10,
        token_count_method="heuristic_subword_bpe_regex_v1",
        review_status=chunk["review_status"],
        visibility=chunk["visibility"],
    )


def test_atomic_checkpoint_single_writer_and_manifest(tmp_path: Path) -> None:
    cm = CheckpointManager(
        checkpoint_dir=tmp_path / "ckpt",
        cache_dir=tmp_path / "cache",
        quarantine_dir=tmp_path / "quar",
    )
    with cm:
        cm2 = CheckpointManager(
            checkpoint_dir=tmp_path / "ckpt",
            cache_dir=tmp_path / "cache",
            quarantine_dir=tmp_path / "quar",
        )
        with pytest.raises(SingleWriterLockError):
            cm2.acquire_writer_lock()

        c1 = _sample_chunk(1)
        pending, reused, rep = cm.plan_resume([c1])
        assert len(pending) == 1 and len(reused) == 0 and rep.cache_misses == 1
        cm.persist_completed_records([_sample_emb_record(c1)])
        manifest = cm.write_manifest()
        assert manifest.db_ingested is False
        assert manifest.status_counts["completed"] == 1


def test_corrupted_checkpoint_and_interrupted_processing_recovery(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "embedding_checkpoint.json").write_text("{corrupt json", encoding="utf-8")

    cm = CheckpointManager(checkpoint_dir=ckpt_dir, cache_dir=tmp_path / "cache", quarantine_dir=tmp_path / "quar")
    c1 = _sample_chunk(1)
    pending, _, rep = cm.plan_resume([c1])
    assert rep.corrupted_checkpoint_recovered == 1
    assert len(list(ckpt_dir.glob("embedding_checkpoint.corrupted.*.bak"))) == 1

    # Simulate interrupted processing
    cm.mark_processing([c1["chunk_id"]])
    cm_restarted = CheckpointManager(checkpoint_dir=ckpt_dir, cache_dir=tmp_path / "cache", quarantine_dir=tmp_path / "quar")
    pending2, _, rep2 = cm_restarted.plan_resume([c1])
    assert len(pending2) == 1
    assert rep2.recovered_interrupted == 1


def test_cache_invalidation_metadata_refresh_and_quarantine(tmp_path: Path) -> None:
    cm = CheckpointManager(checkpoint_dir=tmp_path / "ckpt", cache_dir=tmp_path / "cache", quarantine_dir=tmp_path / "quar")
    c1 = _sample_chunk(1, review_status="requires_human_review")
    cm.plan_resume([c1])
    cm.persist_completed_records([_sample_emb_record(c1)])

    # Non-embedding metadata change -> cache hit with refreshed review_status
    c1_reviewed = _sample_chunk(1, review_status="reviewed")
    pending, reused, rep = cm.plan_resume([c1_reviewed])
    assert len(pending) == 0 and len(reused) == 1 and rep.cache_hits == 1
    assert reused[0].review_status == "reviewed"

    # Model change -> cache miss
    cm_other_model = CheckpointManager(
        checkpoint_dir=tmp_path / "ckpt",
        cache_dir=tmp_path / "cache",
        quarantine_dir=tmp_path / "quar",
        model="other-model",
    )
    pending_m, reused_m, _ = cm_other_model.plan_resume([c1_reviewed])
    assert len(pending_m) == 1 and len(reused_m) == 0

    # Quarantine permanent failure
    cm.record_failure(
        chunk_id=c1["chunk_id"],
        document_id=c1["document_id"],
        embedding_text_hash=c1["embedding_text_hash"],
        error_type="InvalidRequestError",
        sanitized_error="Bad input",
        status="permanently_failed",
        attempt_count=1,
        review_status=c1["review_status"],
        visibility=c1["visibility"],
    )
    assert (tmp_path / "quar" / f"{c1['chunk_id']}.json").exists()


def test_offline_vs_live_cache_isolation_and_stale_lock_recovery(tmp_path: Path) -> None:
    cm_mock = CheckpointManager(
        checkpoint_dir=tmp_path / "ckpt_iso",
        cache_dir=tmp_path / "cache_iso",
        quarantine_dir=tmp_path / "quar_iso",
        execution_mode="offline_mocked",
    )
    c1 = _sample_chunk(1)
    cm_mock.plan_resume([c1])
    cm_mock.persist_completed_records([_sample_emb_record(c1)])

    # Live mode must NOT reuse offline_mocked vectors
    cm_live = CheckpointManager(
        checkpoint_dir=tmp_path / "ckpt_iso",
        cache_dir=tmp_path / "cache_iso",
        quarantine_dir=tmp_path / "quar_iso",
        execution_mode="live",
    )
    pending_live, reused_live, _ = cm_live.plan_resume([c1])
    assert len(pending_live) == 1 and len(reused_live) == 0

    # Stale lock from dead PID (999999) is safely recovered
    lock_path = tmp_path / "ckpt_iso" / "checkpoint.lock"
    lock_path.write_text("pid=999999 acquired_at=2026-12-07T00:00:00Z\n", encoding="utf-8")
    cm_live.acquire_writer_lock()
    assert cm_live._lock_acquired is True
    cm_live.release_writer_lock()
