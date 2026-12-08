import json
import logging
import time
from pathlib import Path
from typing import Any

from psycopg import AsyncConnection

from app.ai.rag.embeddings.batch_processor import BatchProcessor
from app.ai.rag.embeddings.checkpoint_manager import CheckpointManager
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider
from app.ai.rag.embeddings.models import sanitize_sensitive_data
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.ai.rag.rag_ingestion import RAGIngestionPipeline
from app.database.repositories import IngestionRunRepository
from app.schemas.batch import BatchConfiguration
from app.schemas.embedding import EmbeddingRecord
from app.schemas.ingestion import (
    IngestionConfiguration,
    IngestionFailure,
    IngestionResult,
    IngestionStageResult,
)

logger = logging.getLogger(__name__)


class IngestionService:
    """Orchestrates dry-run, offline simulation, live ingestion, resume, and verification."""

    def __init__(self, config: IngestionConfiguration | None = None) -> None:
        self.config = config or IngestionConfiguration()
        self.pipeline = RAGIngestionPipeline(self.config)

    async def run(
        self,
        provider: EmbeddingProvider | None = None,
        quota_manager: QuotaManager | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        conn: AsyncConnection | None = None,
        audit_conn: AsyncConnection | None = None,
        report_path: Path | str | None = Path("data/reports/ingestion_report.json"),
    ) -> IngestionResult:
        """Execute ingestion according to config.mode without holding DB tx open during API calls."""
        t_wall_start = time.perf_counter()
        bundle = self.pipeline.load_and_validate_inputs()
        fingerprint = self.pipeline.compute_dataset_fingerprint()

        existing_db_hashes: dict[str, str] = {}
        if conn is not None:
            existing_db_hashes = await self.pipeline.fetch_existing_db_embedding_hashes(
                conn,
                fingerprint.embedding_config_hash,
            )

        plan, chunks_needed = self.pipeline.build_plan(
            bundle=bundle,
            fingerprint=fingerprint,
            existing_db_hashes=existing_db_hashes,
            checkpoint_manager=checkpoint_manager,
        )

        if self.config.mode == "verify":
            if conn is None:
                raise ValueError("Database connection is required for verify mode.")
            expected_q_ids = {q["question_id"] for q in bundle["questions"]}
            expected_r_ids = {r["resource_id"] for r in bundle["learning_resources"]}
            ver = await self.pipeline.verify_database_integrity(
                conn,
                expected_question_ids=expected_q_ids,
                expected_resource_ids=expected_r_ids,
            )
            result = IngestionResult(
                execution_mode="verify",
                status="completed" if ver.is_valid else "failed",
                dataset_fingerprint=fingerprint,
                plan=plan,
                verification=ver,
                total_wall_clock_duration_ms=round((time.perf_counter() - t_wall_start) * 1000.0, 2),
                errors=ver.errors,
                warnings=ver.warnings,
            )
            self._write_report(report_path, result)
            return result

        if self.config.mode == "dry_run":
            result = IngestionResult(
                execution_mode="dry_run",
                status="completed",
                dataset_fingerprint=fingerprint,
                plan=plan,
                stages=[
                    IngestionStageResult(
                        stage_name="dry_run_planning",
                        status="completed",
                        expected_count=plan.total_chunks,
                        processed_count=plan.total_chunks,
                    )
                ],
            )
            self._write_report(report_path, result)
            return result

        if provider is None:
            raise ValueError("EmbeddingProvider is required for offline_mocked or live ingestion.")

        run_id: str | None = None
        if audit_conn is not None:
            run_id = await IngestionRunRepository.create_run(
                audit_conn,
                dataset_fingerprint=fingerprint.fingerprint_sha256,
                provider=self.config.embedding_provider,
                model=self.config.embedding_model,
                dimensions=self.config.embedding_dimensions,
                expected_count=plan.total_chunks,
            )
            await audit_conn.commit()

        stages: list[IngestionStageResult] = []
        failures: list[IngestionFailure] = []
        actual_api_calls = 0
        mock_api_calls = 0
        successful_batch_requests = 0
        failed_batch_requests = 0
        retry_attempts = 0
        reused_cached_vectors = 0
        newly_generated_vectors = 0
        estimated_input_tokens = 0
        provider_reported_tokens = 0
        max_observed_concurrency = 0
        quota_wait_duration_ms = 0.0
        emb_duration_ms = 0.0
        db_duration_ms = 0.0
        db_committed = False
        checkpoint_reconciled = False
        generated_records: list[EmbeddingRecord] = []

        try:
            # Stage 1: External/Mocked Embedding Generation + Checkpointing (NO DB tx open!)
            already_all_in_db = (
                not chunks_needed
                and plan.total_chunks > 0
                and plan.existing_db_embeddings == plan.total_chunks
            )
            if already_all_in_db:
                db_committed = True
                if checkpoint_manager is not None:
                    checkpoint_manager.reconcile_db_ingested(existing_db_hashes)
                    checkpoint_manager.write_manifest(db_ingested=True)
                    checkpoint_reconciled = True
                stages.append(
                    IngestionStageResult(
                        stage_name="embedding_generation",
                        status="completed",
                        expected_count=0,
                        processed_count=0,
                        skipped_count=plan.existing_db_embeddings,
                        duration_ms=0.0,
                    )
                )
            elif chunks_needed or checkpoint_manager is not None:
                t_emb = time.perf_counter()
                wait_before = quota_manager.total_wait_seconds if quota_manager is not None else 0.0
                batch_cfg = BatchConfiguration(
                    batch_size=self.config.batch_size,
                    max_concurrency=self.config.max_concurrency,
                    max_retries=self.config.max_retries,
                    embedding_provider=self.config.embedding_provider,  # type: ignore[arg-type]
                    embedding_model=self.config.embedding_model,
                    embedding_dimensions=self.config.embedding_dimensions,
                    task_type=self.config.task_type,  # type: ignore[arg-type]
                    max_api_requests=self.config.max_external_api_requests,
                )
                processor = BatchProcessor(
                    provider=provider,
                    config=batch_cfg,
                    execution_mode="live" if self.config.mode == "live" else "offline_mocked",
                    quota_manager=quota_manager,
                    checkpoint_manager=checkpoint_manager,
                )
                target_chunks = bundle["chunks"] if checkpoint_manager is not None else chunks_needed
                generated_records, batch_failures, batch_report = await processor.process_chunks(target_chunks)
                emb_duration_ms = round((time.perf_counter() - t_emb) * 1000.0, 2)
                if quota_manager is not None:
                    quota_wait_duration_ms = round((quota_manager.total_wait_seconds - wait_before) * 1000.0, 2)
                actual_api_calls = batch_report.actual_api_request_count
                mock_api_calls = batch_report.mock_provider_request_count
                successful_batch_requests = batch_report.completed_batches
                failed_batch_requests = batch_report.failed_batches
                retry_attempts = batch_report.retry_attempts
                reused_cached_vectors = batch_report.reused_embedding_inputs + batch_report.skipped_records
                newly_generated_vectors = max(0, len(generated_records) - reused_cached_vectors)
                estimated_input_tokens = batch_report.estimated_input_tokens
                provider_reported_tokens = batch_report.provider_reported_tokens or 0
                max_observed_concurrency = batch_report.max_observed_concurrency
                for bf in batch_failures:
                    failures.append(
                        IngestionFailure(
                            stage="embedding_generation",
                            record_id=bf.chunk_id,
                            error_type=bf.error_type,
                            sanitized_error=bf.sanitized_error,
                        )
                    )
                stages.append(
                    IngestionStageResult(
                        stage_name="embedding_generation",
                        status="completed" if not batch_failures else "partially_completed",
                        expected_count=len(target_chunks),
                        processed_count=len(generated_records),
                        failed_count=batch_report.failed_embeddings,
                        skipped_count=batch_report.skipped_records,
                        duration_ms=emb_duration_ms,
                    )
                )

            # Stage 2: Transactional Database Ingestion (catalog -> docs -> chunks -> embeddings)
            if conn is not None and generated_records:
                t_db = time.perf_counter()
                emb_by_cid = {r.chunk_id: r for r in generated_records}
                ordered_embs = [emb_by_cid[c["chunk_id"]] for c in bundle["chunks"] if c["chunk_id"] in emb_by_cid]
                counts = await self.pipeline.ingest_bundle_in_transaction(conn, bundle, ordered_embs)
                db_duration_ms = round((time.perf_counter() - t_db) * 1000.0, 2)
                db_committed = True
                stages.append(
                    IngestionStageResult(
                        stage_name="database_ingestion",
                        status="completed",
                        expected_count=sum(counts.values()),
                        processed_count=sum(counts.values()),
                        duration_ms=db_duration_ms,
                    )
                )
                if checkpoint_manager is not None:
                    checkpoint_manager.mark_db_ingested([r.chunk_id for r in ordered_embs])
                    checkpoint_manager.reconcile_db_ingested(
                        {r.chunk_id: r.embedding_text_hash for r in ordered_embs}
                    )
                    checkpoint_manager.write_manifest(db_ingested=True)
                    checkpoint_reconciled = True

            final_status = "completed" if not failures else ("partially_completed" if generated_records else "failed")
            if audit_conn is not None and run_id is not None:
                await IngestionRunRepository.finish_run(
                    audit_conn,
                    run_id=run_id,
                    status=final_status,
                    success_count=len(generated_records) if generated_records else plan.existing_db_embeddings,
                    failed_count=len(failures),
                    skipped_count=plan.existing_db_embeddings if already_all_in_db else 0,
                    error_metadata={"errors": [f.sanitized_error for f in failures[:5]]},
                )
                await audit_conn.commit()

            result = IngestionResult(
                execution_mode=self.config.mode,
                status=final_status,
                ingestion_run_id=run_id,
                dataset_fingerprint=fingerprint,
                plan=plan,
                stages=stages,
                failures=failures,
                actual_external_api_requests=actual_api_calls,
                mock_provider_requests=mock_api_calls,
                successful_batch_requests=successful_batch_requests,
                failed_batch_requests=failed_batch_requests,
                retry_attempts=retry_attempts,
                reused_cached_vectors=reused_cached_vectors,
                newly_generated_vectors=newly_generated_vectors,
                estimated_input_tokens=estimated_input_tokens,
                provider_reported_tokens=provider_reported_tokens,
                max_observed_concurrency=max_observed_concurrency,
                quota_wait_duration_ms=quota_wait_duration_ms,
                embedding_generation_duration_ms=emb_duration_ms,
                database_ingestion_duration_ms=db_duration_ms,
                total_wall_clock_duration_ms=round((time.perf_counter() - t_wall_start) * 1000.0, 2),
                db_committed=db_committed,
                checkpoint_reconciled=checkpoint_reconciled,
                errors=[f.sanitized_error for f in failures[:10]],
            )
            self._write_report(report_path, result)
            return result

        except Exception as exc:  # noqa: BLE001
            sanitized = sanitize_sensitive_data(str(exc))
            if audit_conn is not None and run_id is not None:
                await IngestionRunRepository.finish_run(
                    audit_conn,
                    run_id=run_id,
                    status="failed",
                    success_count=0,
                    failed_count=plan.total_chunks,
                    skipped_count=0,
                    error_metadata={"error_type": type(exc).__name__, "message": sanitized},
                )
                await audit_conn.commit()
            result = IngestionResult(
                execution_mode=self.config.mode,
                status="failed",
                ingestion_run_id=run_id,
                dataset_fingerprint=fingerprint,
                plan=plan,
                stages=stages,
                failures=[
                    IngestionFailure(
                        stage="ingestion_transaction",
                        record_id="batch",
                        error_type=type(exc).__name__,
                        sanitized_error=sanitized,
                    )
                ],
                actual_external_api_requests=actual_api_calls,
                mock_provider_requests=mock_api_calls,
                db_committed=False,
                checkpoint_reconciled=False,
                errors=[sanitized],
            )
            self._write_report(report_path, result)
            return result

    @staticmethod
    def _write_report(report_path: Path | str | None, result: IngestionResult) -> None:
        if report_path is None:
            return
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
