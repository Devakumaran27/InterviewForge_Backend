"""Phase 15.5.5 — Three essential tests for targeted question bank and RAG synchronization."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.schemas.embedding import EmbeddingResponse
from app.services.targeted_rag_sync import (
    TARGETED_QUESTION_IDS,
    build_targeted_sync_artifacts,
    sync_targeted_questions,
)


def _mock_conn(
    db_docs: dict[str, str],
    db_chks: dict[str, str],
    *,
    db_qs: dict[str, str] | None = None,
    db_embs: dict[str, str] | None = None,
) -> Any:
    class _FakeCursor:
        def __init__(self) -> None:
            self._rows: list[tuple[Any, ...]] = []

        async def __aenter__(self) -> _FakeCursor:
            return self

        async def __aexit__(self, *_: Any) -> None:
            return None

        async def execute(self, sql: str, params: Any = None) -> None:
            if "FROM interviewforge.question_bank" in sql:
                self._rows = list((db_qs or {}).items())
            elif "FROM interviewforge.rag_documents WHERE source_record_id" in sql:
                self._rows = list(db_docs.items())
            elif "FROM interviewforge.rag_chunks WHERE source_record_id" in sql:
                self._rows = list(db_chks.items())
            elif "FROM interviewforge.rag_embeddings" in sql:
                self._rows = list((db_embs if db_embs is not None else db_chks).items())
            elif "SELECT content_hash FROM interviewforge.rag_documents WHERE document_id" in sql:
                did = params[0]
                self._rows = [(db_docs[did],)] if did in db_docs else []
            else:
                self._rows = []

        async def fetchall(self) -> list[tuple[Any, ...]]:
            return self._rows

        async def fetchone(self) -> tuple[Any, ...] | None:
            return self._rows[0] if self._rows else None

    class _FakeConn:
        def __init__(self) -> None:
            self.rolled_back = False

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

        @asynccontextmanager
        async def transaction(self) -> Any:
            try:
                yield
            except Exception:
                self.rolled_back = True
                raise

    return _FakeConn()


def _mock_responses(count: int, *, dim: int = 768) -> list[EmbeddingResponse]:
    vec = [1.0] + [0.0] * (dim - 1)
    return [
        EmbeddingResponse.model_construct(
            embedding=vec,
            embedding_provider="gemini",
            embedding_model="gemini-embedding-001",
            embedding_dimensions=dim,
            task_type="RETRIEVAL_DOCUMENT",
            token_count=120,
            token_count_method="estimated_char_heuristic",
            execution_mode="offline_mocked",
        )
        for _ in range(count)
    ]


def test_targeted_sync_succeeds_with_mocked_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 1: Successful targeted sync batches 15 chunks in 1 call and updates all 4 tables."""
    base = build_targeted_sync_artifacts()
    stale_docs = {k: "0" * 64 for k in base.old_doc_hashes}
    stale_chks = {k: "0" * 64 for k in base.old_chunk_hashes}
    artifacts = replace(base, old_doc_hashes=stale_docs, old_chunk_hashes=stale_chks)
    assert len(artifacts.questions) == 15 and len(artifacts.chunks) == 15
    docs_out = tmp_path / "question_documents.json"
    chks_out = tmp_path / "question_chunks.json"
    conn = _mock_conn(stale_docs, stale_chks)
    provider = MagicMock(embed_documents=AsyncMock(return_value=_mock_responses(15)))

    monkeypatch.setattr("app.services.targeted_rag_sync.CatalogRepository.upsert_question", AsyncMock())
    monkeypatch.setattr("app.services.targeted_rag_sync.RAGStorageRepository.upsert_document", AsyncMock())
    monkeypatch.setattr("app.services.targeted_rag_sync.RAGStorageRepository.upsert_chunk", AsyncMock())
    monkeypatch.setattr("app.services.targeted_rag_sync.VectorStore.upsert_embedding", AsyncMock())

    report = asyncio.run(
        sync_targeted_questions(
            conn, provider=provider, artifacts=artifacts, dry_run=False, documents_path=docs_out, chunks_path=chks_out
        )
    )
    assert report.status == "completed" and report.actual_api_requests == 1
    assert report.updated_counts == {
        "question_bank": 15,
        "rag_documents": 15,
        "rag_chunks": 15,
        "rag_embeddings": 15,
    }
    assert provider.embed_documents.await_count == 1
    assert len(json.loads(docs_out.read_text(encoding="utf-8"))) == 100


def test_targeted_sync_rejects_invalid_embeddings_and_rolls_back_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 2: Invalid embedding dimensions or DB upsert errors roll back DB and preserve local files."""
    base = build_targeted_sync_artifacts()
    stale_docs = {k: "0" * 64 for k in base.old_doc_hashes}
    stale_chks = {k: "0" * 64 for k in base.old_chunk_hashes}
    artifacts = replace(base, old_doc_hashes=stale_docs, old_chunk_hashes=stale_chks)
    docs_out = tmp_path / "question_documents.json"
    docs_out.write_text("ORIGINAL", encoding="utf-8")
    conn = _mock_conn(stale_docs, stale_chks)
    bad_provider = MagicMock(embed_documents=AsyncMock(return_value=_mock_responses(15, dim=256)))

    with pytest.raises(ValueError, match="Invalid vector"):
        asyncio.run(
            sync_targeted_questions(
                conn, provider=bad_provider, artifacts=artifacts, dry_run=False, documents_path=docs_out
            )
        )
    assert docs_out.read_text(encoding="utf-8") == "ORIGINAL"

    good_provider = MagicMock(embed_documents=AsyncMock(return_value=_mock_responses(15)))
    monkeypatch.setattr("app.services.targeted_rag_sync.CatalogRepository.upsert_question", AsyncMock())
    monkeypatch.setattr(
        "app.services.targeted_rag_sync.RAGStorageRepository.upsert_document",
        AsyncMock(side_effect=RuntimeError("db_write_failure")),
    )
    with pytest.raises(RuntimeError, match="db_write_failure"):
        asyncio.run(
            sync_targeted_questions(
                conn, provider=good_provider, artifacts=artifacts, dry_run=False, documents_path=docs_out
            )
        )
    assert conn.rolled_back is True and docs_out.read_text(encoding="utf-8") == "ORIGINAL"


def test_targeted_sync_idempotency_and_unaffected_preservation(tmp_path: Path) -> None:
    """Test 3: Already-synced 4-table records make 0 API calls, reconcile interrupted local files, and preserve 85 items."""
    artifacts = build_targeted_sync_artifacts()
    synced_qs = {q["question_id"]: q["source"]["content_hash"] for q in artifacts.questions}
    synced_docs = {d["document_id"]: d["content_hash"] for d in artifacts.documents}
    synced_chks = {c["chunk_id"]: c["embedding_text_hash"] for c in artifacts.chunks}
    conn = _mock_conn(synced_docs, synced_chks, db_qs=synced_qs, db_embs=synced_chks)
    provider = MagicMock(embed_documents=AsyncMock())

    docs_out = tmp_path / "question_documents.json"
    docs_out.write_text("STALE_INTERRUPTED_WRITE", encoding="utf-8")
    reconcile_report = asyncio.run(
        sync_targeted_questions(conn, provider=provider, artifacts=artifacts, dry_run=False, documents_path=docs_out)
    )
    assert reconcile_report.status == "reconciled_local_artifacts" and reconcile_report.actual_api_requests == 0
    assert len(json.loads(docs_out.read_text(encoding="utf-8"))) == 100

    report = asyncio.run(
        sync_targeted_questions(conn, provider=provider, artifacts=artifacts, dry_run=False, documents_path=docs_out)
    )
    assert report.status == "already_synchronized" and report.actual_api_requests == 0 and report.skipped_unchanged == 15
    assert provider.embed_documents.await_count == 0
    untouched = [d for d in artifacts.all_documents if d["source_record_id"] not in set(TARGETED_QUESTION_IDS)]
    assert len(untouched) == 85
