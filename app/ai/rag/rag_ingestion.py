import hashlib
import json
import math
from pathlib import Path
from typing import Any

from psycopg import AsyncConnection

from app.ai.rag.data_validator import DataValidator
from app.ai.rag.embeddings.checkpoint_manager import CheckpointManager
from app.ai.rag.token_counter import TokenCounter
from app.database.repositories import CatalogRepository, RAGStorageRepository
from app.database.vector_store import VectorStore, compute_embedding_config_hash
from app.schemas.chunk import ChunkRecord
from app.schemas.document import DocumentRecord
from app.schemas.embedding import EmbeddingRecord
from app.schemas.ingestion import (
    DatasetFingerprint,
    IngestionConfiguration,
    IngestionPlan,
    IngestionVerificationReport,
)

EXPECTED_KNOWLEDGE_COUNTS: dict[str, int] = {
    "job_descriptions": 10,
    "question_bank": 100,
    "evaluation_rubrics": 100,
    "learning_resources": 30,
    "rag_documents": 130,
    "rag_chunks": 130,
    "rag_embeddings": 130,
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RAGIngestionPipeline:
    """Modular preflight, fingerprinting, planning, transaction, and verification pipeline."""

    def __init__(self, config: IngestionConfiguration | None = None) -> None:
        self.config = config or IngestionConfiguration()
        self.token_counter = TokenCounter()

    def load_and_validate_inputs(self) -> dict[str, list[dict[str, Any]]]:
        """Load curated catalog, documents, and chunks and validate all invariants."""
        p_dir = Path(self.config.processed_dir)
        d_dir = Path(self.config.documents_dir)
        c_dir = Path(self.config.chunks_dir)

        required_files = [
            p_dir / "mvp_job_descriptions.json",
            p_dir / "mvp_questions.json",
            p_dir / "mvp_rubrics.json",
            p_dir / "mvp_learning_resources.json",
            d_dir / "question_documents.json",
            d_dir / "resource_documents.json",
            c_dir / "question_chunks.json",
            c_dir / "resource_chunks.json",
        ]
        for path in required_files:
            if not path.exists():
                raise FileNotFoundError(f"Required ingestion input file missing: {path}")

        jds = json.loads((p_dir / "mvp_job_descriptions.json").read_text(encoding="utf-8"))
        questions = json.loads((p_dir / "mvp_questions.json").read_text(encoding="utf-8"))
        rubrics = json.loads((p_dir / "mvp_rubrics.json").read_text(encoding="utf-8"))
        resources = json.loads((p_dir / "mvp_learning_resources.json").read_text(encoding="utf-8"))
        q_docs = json.loads((d_dir / "question_documents.json").read_text(encoding="utf-8"))
        r_docs = json.loads((d_dir / "resource_documents.json").read_text(encoding="utf-8"))
        q_chunks = json.loads((c_dir / "question_chunks.json").read_text(encoding="utf-8"))
        r_chunks = json.loads((c_dir / "resource_chunks.json").read_text(encoding="utf-8"))

        val_report = DataValidator().validate_all(
            questions=questions,
            rubrics=rubrics,
            job_descriptions=jds,
            learning_resources=resources,
        )
        if not val_report["is_valid"]:
            raise ValueError(f"Catalog validation failed: {val_report['errors'][:3]}")

        for doc in q_docs + r_docs:
            parsed_doc = DocumentRecord.model_validate(doc)
            if parsed_doc.source_record_id.startswith("eval_"):
                raise ValueError(f"Held-out evaluation record found in documents: {parsed_doc.source_record_id}")

        for ch in q_chunks + r_chunks:
            parsed_ch = ChunkRecord.model_validate(ch)
            if parsed_ch.source_record_id.startswith("eval_"):
                raise ValueError(f"Held-out evaluation record found in chunks: {parsed_ch.source_record_id}")

        return {
            "job_descriptions": jds,
            "questions": questions,
            "rubrics": rubrics,
            "learning_resources": resources,
            "documents": q_docs + r_docs,
            "chunks": q_chunks + r_chunks,
        }

    def compute_dataset_fingerprint(self) -> DatasetFingerprint:
        """Compute deterministic SHA-256 fingerprint without timestamps."""
        p_dir = Path(self.config.processed_dir)
        d_dir = Path(self.config.documents_dir)
        c_dir = Path(self.config.chunks_dir)

        files = {
            "mvp_job_descriptions.json": p_dir / "mvp_job_descriptions.json",
            "mvp_questions.json": p_dir / "mvp_questions.json",
            "mvp_rubrics.json": p_dir / "mvp_rubrics.json",
            "mvp_learning_resources.json": p_dir / "mvp_learning_resources.json",
            "question_documents.json": d_dir / "question_documents.json",
            "resource_documents.json": d_dir / "resource_documents.json",
            "question_chunks.json": c_dir / "question_chunks.json",
            "resource_chunks.json": c_dir / "resource_chunks.json",
        }
        file_hashes = {name: _sha256_file(path) for name, path in sorted(files.items())}
        schema_versions = {"catalog": "1.0.0", "document": "1.0.0", "chunk": "1.0.0", "embedding": "1.0.0"}
        emb_cfg_hash = compute_embedding_config_hash(
            self.config.embedding_provider,
            self.config.embedding_model,
            self.config.embedding_dimensions,
            self.config.task_type,
        )
        canonical = json.dumps(
            {
                "file_hashes": file_hashes,
                "schema_versions": schema_versions,
                "embedding_config_hash": emb_cfg_hash,
            },
            sort_keys=True,
        )
        fp_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return DatasetFingerprint(
            fingerprint_sha256=fp_sha,
            file_hashes=file_hashes,
            schema_versions=schema_versions,
            embedding_config_hash=emb_cfg_hash,
        )

    def build_plan(
        self,
        bundle: dict[str, list[dict[str, Any]]],
        fingerprint: DatasetFingerprint,
        existing_db_hashes: dict[str, str] | None = None,
        checkpoint_manager: CheckpointManager | None = None,
    ) -> tuple[IngestionPlan, list[dict[str, Any]]]:
        """Determine which chunks already have valid DB/cache embeddings vs require generation."""
        existing_db_hashes = existing_db_hashes or {}
        chunks = bundle["chunks"]

        db_hits = 0
        cache_hits = 0
        chunks_needed: list[dict[str, Any]] = []

        for ch in chunks:
            cid = ch["chunk_id"]
            if existing_db_hashes.get(cid) == ch["embedding_text_hash"]:
                db_hits += 1
                continue
            if checkpoint_manager is not None:
                cached, _corrupted = checkpoint_manager.get_valid_cache_entry(ch["embedding_text_hash"])
                if cached is not None:
                    cache_hits += 1
                    continue
            chunks_needed.append(ch)

        planned_batches = math.ceil(len(chunks_needed) / self.config.batch_size) if chunks_needed else 0
        est_tokens = sum(max(1, self.token_counter.count_tokens(c["embedding_text"])) for c in chunks_needed)

        plan = IngestionPlan(
            dataset_fingerprint=fingerprint.fingerprint_sha256,
            total_job_descriptions=len(bundle["job_descriptions"]),
            total_questions=len(bundle["questions"]),
            total_rubrics=len(bundle["rubrics"]),
            total_learning_resources=len(bundle["learning_resources"]),
            total_documents=len(bundle["documents"]),
            total_chunks=len(chunks),
            existing_db_embeddings=db_hits,
            reusable_cached_embeddings=cache_hits,
            chunks_requiring_generation=len(chunks_needed),
            planned_initial_batch_requests=planned_batches,
            max_permitted_retry_requests=planned_batches * self.config.max_retries,
            estimated_tokens_to_embed=est_tokens,
        )
        return plan, chunks_needed

    @staticmethod
    async def fetch_existing_db_embedding_hashes(
        conn: AsyncConnection,
        embedding_config_hash: str,
    ) -> dict[str, str]:
        """Return {chunk_id: embedding_text_hash} currently stored in rag_embeddings."""
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT chunk_id, embedding_text_hash
                FROM interviewforge.rag_embeddings
                WHERE embedding_config_hash = %s;
                """,
                (embedding_config_hash,),
            )
            return {r[0]: r[1] for r in await cur.fetchall()}

    @staticmethod
    async def ingest_bundle_in_transaction(
        conn: AsyncConnection,
        bundle: dict[str, list[dict[str, Any]]],
        embeddings: list[EmbeddingRecord],
    ) -> dict[str, int]:
        """Ingest catalog, documents, chunks, and embeddings in FK dependency order inside 1 transaction."""
        async with conn.transaction():
            for jd in bundle["job_descriptions"]:
                await CatalogRepository.upsert_job_description(conn, jd)
            for q in bundle["questions"]:
                await CatalogRepository.upsert_question(conn, q)
            for rub in bundle["rubrics"]:
                await CatalogRepository.upsert_rubric(conn, rub)
            for res in bundle["learning_resources"]:
                await CatalogRepository.upsert_learning_resource(conn, res)
            for doc in bundle["documents"]:
                await RAGStorageRepository.upsert_document(conn, doc)
            for ch in bundle["chunks"]:
                await RAGStorageRepository.upsert_chunk(conn, ch)
            for emb in embeddings:
                await VectorStore.upsert_embedding(conn, emb)

        return {
            "job_descriptions": len(bundle["job_descriptions"]),
            "question_bank": len(bundle["questions"]),
            "evaluation_rubrics": len(bundle["rubrics"]),
            "learning_resources": len(bundle["learning_resources"]),
            "rag_documents": len(bundle["documents"]),
            "rag_chunks": len(bundle["chunks"]),
            "rag_embeddings": len(embeddings),
        }

    @staticmethod
    async def verify_database_integrity(
        conn: AsyncConnection,
        expected_question_ids: set[str] | None = None,
        expected_resource_ids: set[str] | None = None,
    ) -> IngestionVerificationReport:
        """Run read-only integrity, vector-norm/dimension, and count checks across Supabase."""
        errors: list[str] = []
        warnings: list[str] = []
        counts: dict[str, int] = {}

        async with conn.cursor() as cur:
            for tbl in EXPECTED_KNOWLEDGE_COUNTS:
                await cur.execute(f"SELECT COUNT(*) FROM interviewforge.{tbl};")
                counts[tbl] = int((await cur.fetchone())[0])

            for tbl, exp in EXPECTED_KNOWLEDGE_COUNTS.items():
                if counts[tbl] != exp:
                    errors.append(f"Table '{tbl}' count {counts[tbl]} != expected {exp}.")

            await cur.execute("SELECT COUNT(*) FROM interviewforge.schema_migrations;")
            schema_migrations_count = int((await cur.fetchone())[0])
            if schema_migrations_count < 3:
                errors.append(f"Expected >= 3 schema_migrations, found {schema_migrations_count}.")

            await cur.execute("SELECT COUNT(*) FROM interviewforge.ingestion_runs;")
            ingestion_runs_count = int((await cur.fetchone())[0])

            await cur.execute(
                """
                SELECT COUNT(*) FROM interviewforge.rag_documents d
                LEFT JOIN interviewforge.question_bank q ON q.question_id = d.question_id
                LEFT JOIN interviewforge.learning_resources r ON r.resource_id = d.resource_id
                WHERE (d.document_type = 'question_document' AND q.question_id IS NULL)
                   OR (d.document_type = 'resource_document' AND r.resource_id IS NULL);
                """
            )
            orphaned_docs = int((await cur.fetchone())[0])

            await cur.execute(
                """
                SELECT COUNT(*) FROM interviewforge.rag_chunks c
                LEFT JOIN interviewforge.rag_documents d ON d.document_id = c.document_id
                WHERE d.document_id IS NULL;
                """
            )
            orphaned_chunks = int((await cur.fetchone())[0])

            await cur.execute(
                """
                SELECT COUNT(*) FROM interviewforge.rag_embeddings e
                LEFT JOIN interviewforge.rag_chunks c ON c.chunk_id = e.chunk_id
                WHERE c.chunk_id IS NULL;
                """
            )
            orphaned_embs = int((await cur.fetchone())[0])

            await cur.execute(
                """
                SELECT COUNT(*) FROM interviewforge.rag_embeddings e
                JOIN interviewforge.rag_chunks c ON c.chunk_id = e.chunk_id
                WHERE e.embedding_text_hash <> c.embedding_text_hash;
                """
            )
            stale_embs = int((await cur.fetchone())[0])

            await cur.execute(
                """
                SELECT COUNT(*) FROM interviewforge.rag_chunks
                WHERE document_type = 'question_document' AND visibility = 'candidate_safe';
                """
            )
            invalid_vis = int((await cur.fetchone())[0])

            await cur.execute(
                "SELECT COUNT(*) FROM interviewforge.rag_chunks WHERE source_record_id LIKE 'eval_%';"
            )
            eval_leaks = int((await cur.fetchone())[0])

            await cur.execute(
                "SELECT COUNT(*) FROM interviewforge.rag_embeddings WHERE vector_dims(embedding) <> 768;"
            )
            invalid_dims = int((await cur.fetchone())[0])

            await cur.execute(
                """
                SELECT COUNT(*) FROM interviewforge.rag_embeddings
                WHERE ABS(SQRT(GREATEST(0.0, -(embedding <#> embedding))) - 1.0) > 1e-4;
                """
            )
            non_unit_norm = int((await cur.fetchone())[0])

            await cur.execute(
                """
                SELECT COUNT(*) FROM interviewforge.rag_embeddings
                WHERE embedding_provider <> 'gemini'
                   OR embedding_model <> 'gemini-embedding-001'
                   OR embedding_dimensions <> 768;
                """
            )
            model_mismatch = int((await cur.fetchone())[0])

            missing_source_ids = 0
            unexpected_source_ids = 0
            if expected_question_ids is not None:
                await cur.execute("SELECT question_id FROM interviewforge.question_bank;")
                actual_q_ids = {r[0] for r in await cur.fetchall()}
                missing_source_ids += len(expected_question_ids - actual_q_ids)
                unexpected_source_ids += len(actual_q_ids - expected_question_ids)
            if expected_resource_ids is not None:
                await cur.execute("SELECT resource_id FROM interviewforge.learning_resources;")
                actual_r_ids = {r[0] for r in await cur.fetchall()}
                missing_source_ids += len(expected_resource_ids - actual_r_ids)
                unexpected_source_ids += len(actual_r_ids - expected_resource_ids)

        for label, val in (
            ("orphaned_documents", orphaned_docs),
            ("orphaned_chunks", orphaned_chunks),
            ("orphaned_embeddings", orphaned_embs),
            ("stale_embeddings", stale_embs),
            ("invalid_visibility_count", invalid_vis),
            ("evaluation_leak_count", eval_leaks),
            ("invalid_vector_dims_count", invalid_dims),
            ("non_unit_norm_count", non_unit_norm),
            ("missing_source_ids_count", missing_source_ids),
            ("unexpected_source_ids_count", unexpected_source_ids),
            ("model_metadata_mismatch_count", model_mismatch),
        ):
            if val > 0:
                errors.append(f"Integrity violation: {label}={val}")

        total_knowledge = sum(counts.values())
        return IngestionVerificationReport(
            is_valid=len(errors) == 0,
            table_counts=counts,
            expected_counts=dict(EXPECTED_KNOWLEDGE_COUNTS),
            total_knowledge_records=total_knowledge,
            expected_total_knowledge_records=sum(EXPECTED_KNOWLEDGE_COUNTS.values()),
            orphaned_documents=orphaned_docs,
            orphaned_chunks=orphaned_chunks,
            orphaned_embeddings=orphaned_embs,
            stale_embeddings=stale_embs,
            invalid_visibility_count=invalid_vis,
            evaluation_leak_count=eval_leaks,
            schema_migrations_count=schema_migrations_count,
            ingestion_runs_count=ingestion_runs_count,
            invalid_vector_dims_count=invalid_dims,
            non_unit_norm_count=non_unit_norm,
            missing_source_ids_count=missing_source_ids,
            unexpected_source_ids_count=unexpected_source_ids,
            model_metadata_mismatch_count=model_mismatch,
            errors=errors,
            warnings=warnings,
        )
