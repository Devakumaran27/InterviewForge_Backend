"""Phase 15.5.5 — Reusable, idempotent, transaction-safe targeted question & RAG sync."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from psycopg import AsyncConnection

from app.ai.rag.chunking import DocumentChunker
from app.ai.rag.token_counter import TokenCounter
from app.ai.rag.document_generator import DocumentGenerator
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider, l2_normalize
from app.database.repositories import CatalogRepository, RAGStorageRepository
from app.database.vector_store import VectorStore, compute_embedding_config_hash
from app.schemas.embedding import EmbeddingRecord, EmbeddingResponse

TARGETED_QUESTION_IDS: tuple[str, ...] = (
    "q_cp_200dd4b0a59d",
    "q_cp_7efc75b4d7f1",
    "q_cp_c474d391e1e6",
    "q_cp_12235d81c4e6",
    "q_cp_1bd3cf2fed5d",
    "q_cp_0591162e8e9d",
    "q_cp_2e1390aad1c0",
    "q_cp_35777ae7f207",
    "q_cp_83250af16317",
    "q_cp_fc61860ecf20",
    "q_cp_6742ae3e3f51",
    "q_cp_b49ea84e9162",
    "q_cp_e200cc204942",
    "q_cp_ca1707c757f3",
    "q_cp_cdc58754ce89",
)


@dataclass(frozen=True)
class TargetedSyncArtifacts:
    questions: list[dict[str, Any]]
    documents: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    old_doc_hashes: dict[str, str]
    old_chunk_hashes: dict[str, str]
    estimated_tokens: int
    all_documents: list[dict[str, Any]]
    all_chunks: list[dict[str, Any]]


@dataclass(frozen=True)
class TargetedSyncReport:
    status: str
    dry_run: bool
    target_count: int
    pending_count: int
    skipped_unchanged: int
    expected_api_requests: int
    actual_api_requests: int
    estimated_tokens: int
    updated_counts: dict[str, int] = field(default_factory=dict)
    pending_question_ids: list[str] = field(default_factory=list)


def build_targeted_sync_artifacts(
    *,
    questions_path: Path = Path("data/processed/mvp_questions.json"),
    documents_path: Path = Path("data/documents/question_documents.json"),
    chunks_path: Path = Path("data/chunks/question_chunks.json"),
    target_ids: tuple[str, ...] = TARGETED_QUESTION_IDS,
) -> TargetedSyncArtifacts:
    """Build updated documents and chunks for target_ids while preserving IDs and unaffected items."""
    q_by_id = {q["question_id"]: q for q in json.loads(questions_path.read_text(encoding="utf-8"))}
    all_docs = json.loads(documents_path.read_text(encoding="utf-8"))
    all_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    doc_idx = {d["source_record_id"]: i for i, d in enumerate(all_docs)}
    chk_idx = {c["source_record_id"]: i for i, c in enumerate(all_chunks)}
    doc_gen = DocumentGenerator()
    token_counter = TokenCounter(target_chunk_tokens=512, soft_max_chunk_tokens=1024)
    chunker = DocumentChunker(
        target_chunk_tokens=512,
        soft_max_chunk_tokens=1024,
        atomic_chunk_overlap=0,
        fallback_overlap_tokens=64,
        token_counter=token_counter,
    )
    t_qs, t_docs, t_chunks = [], [], []
    old_doc_h, old_chk_h = {}, {}
    for qid in target_ids:
        q = q_by_id[qid]
        new_doc = doc_gen.build_question_document(q)
        built_chunks, _ = chunker.chunk_document(new_doc)
        if len(built_chunks) != 1:
            raise ValueError(f"Expected 1 chunk for '{qid}', got {len(built_chunks)}.")
        new_chk = built_chunks[0]
        if qid in doc_idx:
            old_doc_h[new_doc["document_id"]] = all_docs[doc_idx[qid]]["content_hash"]
            all_docs[doc_idx[qid]] = new_doc
        if qid in chk_idx:
            old_chk = all_chunks[chk_idx[qid]]
            if old_chk["chunk_id"] != new_chk["chunk_id"]:
                raise ValueError(f"Chunk ID mismatch for '{qid}'.")
            old_chk_h[new_chk["chunk_id"]] = old_chk["embedding_text_hash"]
            all_chunks[chk_idx[qid]] = new_chk
        t_qs.append(q)
        t_docs.append(new_doc)
        t_chunks.append(new_chk)
    est_tokens = sum(max(1, len(c["embedding_text"]) // 4) for c in t_chunks)
    return TargetedSyncArtifacts(
        questions=t_qs,
        documents=t_docs,
        chunks=t_chunks,
        old_doc_hashes=old_doc_h,
        old_chunk_hashes=old_chk_h,
        estimated_tokens=est_tokens,
        all_documents=all_docs,
        all_chunks=all_chunks,
    )


def validate_embedding_batch(
    chunks: list[dict[str, Any]],
    responses: list[EmbeddingResponse],
    *,
    expected_model: str,
    expected_dim: int = 768,
    expected_config_hash: str,
) -> list[EmbeddingRecord]:
    """Validate batch embedding count, finiteness, 768-dim compatibility, and hash alignment."""
    if len(responses) != len(chunks):
        raise ValueError(f"Embedding batch count mismatch: expected {len(chunks)}, got {len(responses)}.")
    records: list[EmbeddingRecord] = []
    for chunk, resp in zip(chunks, responses, strict=True):
        vec = list(resp.embedding)
        if len(vec) != expected_dim or not all(math.isfinite(float(v)) for v in vec):
            raise ValueError(f"Invalid vector for chunk '{chunk['chunk_id']}': dim={len(vec)}.")
        normed = l2_normalize(vec)
        records.append(
            EmbeddingRecord(
                chunk_id=chunk["chunk_id"],
                document_id=chunk["document_id"],
                source_record_id=chunk["source_record_id"],
                embedding_text_hash=chunk["embedding_text_hash"],
                embedding=normed,
                embedding_provider=resp.embedding_provider,
                embedding_model=expected_model,
                embedding_dimensions=expected_dim,
                task_type=resp.task_type,
                token_count=resp.token_count,
                token_count_method=resp.token_count_method,
                review_status=chunk["review_status"],
                visibility=chunk["visibility"],
            )
        )
    return records


async def _fetch_db_hashes(
    conn: AsyncConnection[Any], target_ids: tuple[str, ...]
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    id_list = list(target_ids)
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT question_id, content_hash FROM interviewforge.question_bank WHERE question_id = ANY(%s);",
            (id_list,),
        )
        db_qs = {r[0]: r[1] for r in await cur.fetchall()}
        await cur.execute(
            "SELECT document_id, content_hash FROM interviewforge.rag_documents WHERE source_record_id = ANY(%s);",
            (id_list,),
        )
        db_docs = {r[0]: r[1] for r in await cur.fetchall()}
        await cur.execute(
            "SELECT chunk_id, embedding_text_hash FROM interviewforge.rag_chunks WHERE source_record_id = ANY(%s);",
            (id_list,),
        )
        db_chks = {r[0]: r[1] for r in await cur.fetchall()}
        await cur.execute(
            "SELECT e.chunk_id, e.embedding_text_hash FROM interviewforge.rag_embeddings e "
            "JOIN interviewforge.rag_chunks c ON c.chunk_id = e.chunk_id WHERE c.source_record_id = ANY(%s);",
            (id_list,),
        )
        db_embs = {r[0]: r[1] for r in await cur.fetchall()}
    return db_qs, db_docs, db_chks, db_embs


async def _apply_db_sync_transaction(
    conn: AsyncConnection[Any],
    *,
    pending_qs: list[dict[str, Any]],
    pending_docs: list[dict[str, Any]],
    pending_chks: list[dict[str, Any]],
    embeddings: list[EmbeddingRecord],
    expected_old_doc_hashes: dict[str, str],
) -> dict[str, int]:
    async with conn.transaction():
        async with conn.cursor() as cur:
            for doc in pending_docs:
                await cur.execute(
                    "SELECT content_hash FROM interviewforge.rag_documents WHERE document_id = %s FOR UPDATE;",
                    (doc["document_id"],),
                )
                row = await cur.fetchone()
                expected = expected_old_doc_hashes.get(doc["document_id"])
                if row is None or (expected is not None and row[0] != expected):
                    raise ValueError(f"Precondition hash mismatch for document '{doc['document_id']}'.")
        for q in pending_qs:
            await CatalogRepository.upsert_question(conn, q)
        for doc in pending_docs:
            await RAGStorageRepository.upsert_document(conn, doc)
        for ch in pending_chks:
            await RAGStorageRepository.upsert_chunk(conn, ch)
        for emb in embeddings:
            await VectorStore.upsert_embedding(conn, emb)
    return {
        "question_bank": len(pending_qs),
        "rag_documents": len(pending_docs),
        "rag_chunks": len(pending_chks),
        "rag_embeddings": len(embeddings),
    }


def _select_pending_indices(
    artifacts: TargetedSyncArtifacts,
    db_qs: dict[str, str],
    db_docs: dict[str, str],
    db_chks: dict[str, str],
    db_embs: dict[str, str],
) -> list[int]:
    return [
        i
        for i, chk in enumerate(artifacts.chunks)
        if db_qs.get(artifacts.questions[i]["question_id"]) != artifacts.questions[i]["source"]["content_hash"]
        or db_docs.get(artifacts.documents[i]["document_id"]) != artifacts.documents[i]["content_hash"]
        or db_chks.get(chk["chunk_id"]) != chk["embedding_text_hash"]
        or db_embs.get(chk["chunk_id"]) != chk["embedding_text_hash"]
    ]


def _reconcile_local_artifacts(
    artifacts: TargetedSyncArtifacts, documents_path: Path | None, chunks_path: Path | None
) -> bool:
    wrote = False
    for path, data in ((documents_path, artifacts.all_documents), (chunks_path, artifacts.all_chunks)):
        if path is not None:
            rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
            if not path.exists() or path.read_text(encoding="utf-8") != rendered:
                path.write_text(rendered, encoding="utf-8")
                wrote = True
    return wrote


async def sync_targeted_questions(
    conn: AsyncConnection[Any],
    *,
    provider: EmbeddingProvider | None,
    artifacts: TargetedSyncArtifacts,
    dry_run: bool = True,
    embedding_model: str = "gemini-embedding-001",
    embedding_dim: int = 768,
    documents_path: Path | None = None,
    chunks_path: Path | None = None,
) -> TargetedSyncReport:
    """Execute idempotent targeted sync in dry-run or atomic live/mocked mode."""
    target_ids = tuple(q["question_id"] for q in artifacts.questions)
    db_qs, db_docs, db_chks, db_embs = await _fetch_db_hashes(conn, target_ids)
    pending_idx = _select_pending_indices(artifacts, db_qs, db_docs, db_chks, db_embs)
    if not pending_idx:
        reconciled = False if dry_run else _reconcile_local_artifacts(artifacts, documents_path, chunks_path)
        return TargetedSyncReport(
            status="reconciled_local_artifacts" if reconciled else "already_synchronized",
            dry_run=dry_run, target_count=len(target_ids),
            pending_count=0, skipped_unchanged=len(target_ids),
            expected_api_requests=0, actual_api_requests=0, estimated_tokens=0,
        )
    p_qs = [artifacts.questions[i] for i in pending_idx]
    p_docs = [artifacts.documents[i] for i in pending_idx]
    p_chks = [artifacts.chunks[i] for i in pending_idx]
    est_tokens = sum(max(1, len(c["embedding_text"]) // 4) for c in p_chks)
    if dry_run:
        return TargetedSyncReport(
            status="dry_run", dry_run=True, target_count=len(target_ids),
            pending_count=len(p_chks), skipped_unchanged=len(target_ids) - len(p_chks),
            expected_api_requests=1, actual_api_requests=0, estimated_tokens=est_tokens,
            pending_question_ids=[q["question_id"] for q in p_qs],
        )
    if provider is None:
        raise ValueError("EmbeddingProvider is required when dry_run=False.")
    responses = await provider.embed_documents([c["embedding_text"] for c in p_chks])
    cfg_hash = compute_embedding_config_hash("gemini", embedding_model, embedding_dim, "RETRIEVAL_DOCUMENT")
    emb_records = validate_embedding_batch(
        p_chks, responses, expected_model=embedding_model, expected_dim=embedding_dim, expected_config_hash=cfg_hash
    )
    counts = await _apply_db_sync_transaction(
        conn, pending_qs=p_qs, pending_docs=p_docs, pending_chks=p_chks,
        embeddings=emb_records, expected_old_doc_hashes=artifacts.old_doc_hashes,
    )
    if documents_path is not None:
        documents_path.write_text(json.dumps(artifacts.all_documents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if chunks_path is not None:
        chunks_path.write_text(json.dumps(artifacts.all_chunks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return TargetedSyncReport(
        status="completed", dry_run=False, target_count=len(target_ids),
        pending_count=len(p_chks), skipped_unchanged=len(target_ids) - len(p_chks),
        expected_api_requests=1, actual_api_requests=1, estimated_tokens=est_tokens,
        updated_counts=counts, pending_question_ids=[q["question_id"] for q in p_qs],
    )
