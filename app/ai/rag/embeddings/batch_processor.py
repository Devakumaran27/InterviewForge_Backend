import asyncio
import logging
import random
import time
from typing import Any, Literal

from app.ai.rag.chunking import compute_sha256
from app.ai.rag.embeddings.checkpoint_manager import CheckpointManager
from app.ai.rag.embeddings.embedding_service import EmbeddingProvider
from app.ai.rag.embeddings.models import (
    AuthenticationError,
    DailyQuotaExhaustedError,
    EmbeddingServiceError,
    RateLimitError,
    sanitize_sensitive_data,
)
from app.ai.rag.embeddings.quota_manager import QuotaManager, QuotaWaitExceededError
from app.ai.rag.token_counter import TokenCounter
from app.schemas.batch import (
    BatchConfiguration,
    BatchFailure,
    BatchItem,
    BatchProcessingReport,
    BatchRequest,
    BatchResult,
)
from app.schemas.checkpoint import RecoveryReport
from app.schemas.chunk import ChunkRecord
from app.schemas.embedding import EmbeddingRecord

logger = logging.getLogger(__name__)


class BatchProcessor:
    """Asynchronous batch embedding processor with bounded concurrency and retries."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        config: BatchConfiguration | None = None,
        execution_mode: Literal["offline_mocked", "live"] = "offline_mocked",
        token_counter: TokenCounter | None = None,
        quota_manager: QuotaManager | None = None,
        checkpoint_manager: CheckpointManager | None = None,
    ) -> None:
        self.provider = provider
        self.config = config or BatchConfiguration(
            embedding_model=provider.model_name,
            embedding_dimensions=provider.dimensions,
        )
        self.execution_mode = execution_mode
        self.token_counter = token_counter or TokenCounter()
        self.quota_manager = quota_manager
        self.checkpoint_manager = checkpoint_manager
        self.last_recovery_report: RecoveryReport | None = None
        self.last_quota_reservations: int = 0

    @staticmethod
    def _compute_backoff(
        attempt: int,
        initial_delay: float,
        max_delay: float,
        retry_after: float | None = None,
    ) -> float:
        exp_delay = min(max_delay, initial_delay * (2**attempt))
        jitter = random.uniform(0.0, min(0.5, exp_delay * 0.2))
        delay = min(max_delay, exp_delay + jitter)
        if retry_after is not None and retry_after > 0:
            delay = min(max_delay, max(delay, retry_after))
        return delay

    def _prepare_items(
        self, chunks: list[dict[str, Any]]
    ) -> tuple[list[BatchItem], dict[str, list[BatchItem]], dict[str, int]]:
        """Validate chunks, detect duplicate chunk_ids, and group identical embedding_text_hash."""
        seen_chunk_ids: set[str] = set()
        ordered_items: list[BatchItem] = []
        items_by_hash: dict[str, list[BatchItem]] = {}
        unique_items: list[BatchItem] = []

        for idx, raw_chunk in enumerate(chunks):
            chunk = ChunkRecord.model_validate(raw_chunk)
            if chunk.chunk_id in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id detected: {chunk.chunk_id}")
            seen_chunk_ids.add(chunk.chunk_id)

            expected_hash = compute_sha256(chunk.embedding_text)
            if chunk.embedding_text_hash != expected_hash:
                raise ValueError(
                    f"Chunk[{idx}] '{chunk.chunk_id}' embedding_text_hash mismatch."
                )

            item = BatchItem(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source_record_id=chunk.source_record_id,
                embedding_text=chunk.embedding_text,
                embedding_text_hash=chunk.embedding_text_hash,
                estimated_token_count=max(1, self.token_counter.count_tokens(chunk.embedding_text)),
                review_status=chunk.review_status,
                visibility=chunk.visibility,
            )
            ordered_items.append(item)

            if item.embedding_text_hash not in items_by_hash:
                items_by_hash[item.embedding_text_hash] = [item]
                unique_items.append(item)
            else:
                items_by_hash[item.embedding_text_hash].append(item)

        index_map = {item.chunk_id: i for i, item in enumerate(ordered_items)}
        return unique_items, items_by_hash, index_map

    def plan_batches(self, unique_items: list[BatchItem]) -> list[BatchRequest]:
        """Partition unique items into deterministic BatchRequest objects."""
        batches: list[BatchRequest] = []
        bs = self.config.batch_size
        for b_idx, start in enumerate(range(0, len(unique_items), bs)):
            slice_items = unique_items[start : start + bs]
            batch_id = f"batch_{b_idx:04d}_{slice_items[0].embedding_text_hash[:8]}"
            batches.append(
                BatchRequest(
                    batch_id=batch_id,
                    items=slice_items,
                    embedding_model=self.config.embedding_model,
                    embedding_dimensions=self.config.embedding_dimensions,
                    task_type=self.config.task_type,
                )
            )
        return batches

    async def process_chunks(
        self, chunks: list[dict[str, Any]]
    ) -> tuple[list[EmbeddingRecord], list[BatchFailure], BatchProcessingReport]:
        """Validate, batch, and asynchronously embed chunks with bounded concurrency & retries."""
        t_start = time.perf_counter()
        if not chunks:
            report = BatchProcessingReport(
                execution_mode=self.execution_mode,
                is_valid=True,
                total_input_chunks=0,
                unique_embedding_inputs=0,
                reused_embedding_inputs=0,
                total_planned_batches=0,
                completed_batches=0,
                failed_batches=0,
                successful_embeddings=0,
                failed_embeddings=0,
                skipped_records=0,
                retry_attempts=0,
                actual_api_request_count=0,
                mock_provider_request_count=0,
                total_provider_invocation_count=0,
                estimated_input_tokens=0,
                provider_reported_tokens=None,
                total_processing_time_ms=0.0,
                individual_batch_latencies_ms=[],
                average_request_latency_ms=0.0,
                embeddings_per_second=0.0,
                max_observed_concurrency=0,
                embedding_model=self.config.embedding_model,
                embedding_dimensions=self.config.embedding_dimensions,
            )
            return [], [], report

        if self.checkpoint_manager is not None:
            self.checkpoint_manager.acquire_writer_lock()
        try:
            return await self._process_chunks_inner(chunks, t_start)
        finally:
            if self.checkpoint_manager is not None:
                self.checkpoint_manager.release_writer_lock()

    async def _process_chunks_inner(
        self, chunks: list[dict[str, Any]], t_start: float
    ) -> tuple[list[EmbeddingRecord], list[BatchFailure], BatchProcessingReport]:
        self.last_quota_reservations = 0
        ordered_all_ids = [c["chunk_id"] for c in chunks]
        full_index_map = {cid: i for i, cid in enumerate(ordered_all_ids)}

        reused_records: list[EmbeddingRecord] = []
        recovery_report: RecoveryReport | None = None
        chunks_to_process = chunks

        if self.checkpoint_manager is not None:
            chunks_to_process, reused_records, recovery_report = self.checkpoint_manager.plan_resume(chunks)
            self.last_recovery_report = recovery_report

        if not chunks_to_process:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            if self.checkpoint_manager is not None and recovery_report is not None:
                recovery_report.final_completed = len(reused_records)
                self.checkpoint_manager.write_manifest()
            report = BatchProcessingReport(
                execution_mode=self.execution_mode,
                is_valid=True,
                total_input_chunks=len(chunks),
                unique_embedding_inputs=0,
                reused_embedding_inputs=len(reused_records),
                total_planned_batches=0,
                completed_batches=0,
                failed_batches=0,
                successful_embeddings=len(reused_records),
                failed_embeddings=0,
                skipped_records=0,
                retry_attempts=0,
                actual_api_request_count=0,
                mock_provider_request_count=0,
                total_provider_invocation_count=0,
                estimated_input_tokens=0,
                provider_reported_tokens=None,
                total_processing_time_ms=round(total_ms, 2),
                individual_batch_latencies_ms=[],
                average_request_latency_ms=0.0,
                embeddings_per_second=0.0,
                max_observed_concurrency=0,
                embedding_model=self.config.embedding_model,
                embedding_dimensions=self.config.embedding_dimensions,
            )
            return reused_records, [], report

        unique_items, items_by_hash, _sub_index_map = self._prepare_items(chunks_to_process)
        batches = self.plan_batches(unique_items)
        reused_count = len(reused_records) + (len(chunks_to_process) - len(unique_items))

        semaphore = asyncio.Semaphore(self.config.max_concurrency)
        abort_event = asyncio.Event()
        active_concurrency = 0
        max_observed_concurrency = 0
        concurrency_lock = asyncio.Lock()
        budget_lock = asyncio.Lock()
        budget_used = 0

        async def run_batch(batch: BatchRequest) -> BatchResult:
            nonlocal active_concurrency, max_observed_concurrency, budget_used
            if abort_event.is_set():
                failures = [
                    BatchFailure(
                        batch_id=batch.batch_id,
                        chunk_id=it.chunk_id,
                        document_id=it.document_id,
                        status="skipped",
                        attempt_count=1,
                        error_type="AbortedPriorQuotaOrAuth",
                        retryable=False,
                        sanitized_error="Skipped due to prior quota exhaustion or authentication error.",
                    )
                    for it in batch.items
                ]
                return BatchResult(
                    batch_id=batch.batch_id,
                    status="skipped",
                    attempt_count=1,
                    api_requests_made=0,
                    latency_ms=0.0,
                    failures=failures,
                )

            attempt = 0
            api_calls = 0
            batch_t0 = time.perf_counter()
            last_exc: Exception | None = None

            while attempt <= self.config.max_retries:
                if abort_event.is_set():
                    break
                attempt += 1
                try:
                    if self.checkpoint_manager is not None:
                        target_ids = [
                            t.chunk_id
                            for it in batch.items
                            for t in items_by_hash[it.embedding_text_hash]
                        ]
                        self.checkpoint_manager.mark_processing(target_ids)

                    async with semaphore:
                        if abort_event.is_set():
                            break
                        async with budget_lock:
                            if (
                                self.config.max_api_requests is not None
                                and budget_used >= self.config.max_api_requests
                            ):
                                abort_event.set()
                                break
                            budget_used += 1

                        reservation = None
                        if self.quota_manager is not None:
                            batch_tokens = sum(it.estimated_token_count for it in batch.items)
                            reservation = await self.quota_manager.acquire(
                                request_units=1,
                                estimated_tokens=max(1, batch_tokens),
                            )
                            self.last_quota_reservations += 1

                        async with concurrency_lock:
                            active_concurrency += 1
                            if active_concurrency > max_observed_concurrency:
                                max_observed_concurrency = active_concurrency
                        try:
                            api_calls += 1
                            texts = [it.embedding_text for it in batch.items]
                            responses = await self.provider.embed_documents(texts)
                            if self.quota_manager is not None and reservation is not None:
                                await self.quota_manager.record_outcome(reservation, uncertain=False)
                        except BaseException:
                            if self.quota_manager is not None and reservation is not None:
                                await self.quota_manager.record_outcome(reservation, uncertain=True)
                            raise
                        finally:
                            async with concurrency_lock:
                                active_concurrency -= 1

                    if len(responses) != len(batch.items):
                        raise ValueError(
                            f"Response count mismatch: expected {len(batch.items)}, got {len(responses)}."
                        )

                    records: list[EmbeddingRecord] = []
                    for item, resp in zip(batch.items, responses):
                        for target in items_by_hash[item.embedding_text_hash]:
                            records.append(
                                EmbeddingRecord(
                                    chunk_id=target.chunk_id,
                                    document_id=target.document_id,
                                    source_record_id=target.source_record_id,
                                    embedding_text_hash=target.embedding_text_hash,
                                    embedding=resp.embedding,
                                    embedding_provider=resp.embedding_provider,
                                    embedding_model=resp.embedding_model,
                                    embedding_dimensions=resp.embedding_dimensions,
                                    task_type=resp.task_type,
                                    token_count=resp.token_count,
                                    token_count_method=resp.token_count_method,
                                    review_status=target.review_status,
                                    visibility=target.visibility,
                                )
                            )

                    if self.checkpoint_manager is not None:
                        self.checkpoint_manager.persist_completed_records(records)

                    return BatchResult(
                        batch_id=batch.batch_id,
                        status="completed",
                        attempt_count=attempt,
                        api_requests_made=api_calls,
                        latency_ms=(time.perf_counter() - batch_t0) * 1000.0,
                        records=records,
                    )

                except asyncio.CancelledError:
                    raise
                except (AuthenticationError, DailyQuotaExhaustedError, QuotaWaitExceededError) as exc:
                    last_exc = exc
                    abort_event.set()
                    break
                except EmbeddingServiceError as exc:
                    last_exc = exc
                    if not exc.retryable or attempt > self.config.max_retries:
                        if self.config.max_retries == 0:
                            abort_event.set()
                        break
                    retry_after = exc.retry_after_seconds if isinstance(exc, RateLimitError) else None
                    delay = self._compute_backoff(
                        attempt - 1,
                        self.config.initial_retry_delay,
                        self.config.max_retry_delay,
                        retry_after=retry_after,
                    )
                    await asyncio.sleep(delay)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    break

            err_type = type(last_exc).__name__ if last_exc else "UnknownError"
            retryable_flag = bool(isinstance(last_exc, EmbeddingServiceError) and last_exc.retryable)
            is_quota_or_abort = isinstance(last_exc, (DailyQuotaExhaustedError, QuotaWaitExceededError)) or (
                abort_event.is_set() and last_exc is None
            )
            status_val = "skipped" if is_quota_or_abort else "permanently_failed"
            ckpt_status = "deferred" if is_quota_or_abort else "permanently_failed"
            sanitized_msg = sanitize_sensitive_data(str(last_exc) if last_exc else "Batch aborted.")

            failures: list[BatchFailure] = []
            for item in batch.items:
                for target in items_by_hash[item.embedding_text_hash]:
                    if self.checkpoint_manager is not None:
                        self.checkpoint_manager.record_failure(
                            chunk_id=target.chunk_id,
                            document_id=target.document_id,
                            embedding_text_hash=target.embedding_text_hash,
                            error_type=err_type,
                            sanitized_error=sanitized_msg,
                            status=ckpt_status,
                            attempt_count=max(1, attempt),
                            review_status=target.review_status,
                            visibility=target.visibility,
                        )
                    failures.append(
                        BatchFailure(
                            batch_id=batch.batch_id,
                            chunk_id=target.chunk_id,
                            document_id=target.document_id,
                            status=status_val,
                            attempt_count=max(1, attempt),
                            error_type=err_type,
                            retryable=retryable_flag,
                            sanitized_error=sanitized_msg,
                        )
                    )
            return BatchResult(
                batch_id=batch.batch_id,
                status=status_val,
                attempt_count=max(1, attempt),
                api_requests_made=api_calls,
                latency_ms=(time.perf_counter() - batch_t0) * 1000.0,
                failures=failures,
            )

        results = await asyncio.gather(*(run_batch(b) for b in batches))

        all_records: list[EmbeddingRecord] = list(reused_records)
        all_failures: list[BatchFailure] = []
        completed_batches = 0
        failed_batches = 0
        skipped_records = 0
        retry_attempts = 0
        total_api_requests = 0
        total_req_latency = 0.0

        for res in results:
            total_api_requests += res.api_requests_made
            total_req_latency += res.latency_ms
            if res.attempt_count > 1:
                retry_attempts += res.attempt_count - 1
            if res.status == "completed":
                completed_batches += 1
                all_records.extend(res.records)
            else:
                failed_batches += 1
                all_failures.extend(res.failures)
                if res.status == "skipped":
                    skipped_records += len(res.failures)

        all_records.sort(key=lambda r: full_index_map[r.chunk_id])
        all_failures.sort(key=lambda f: full_index_map[f.chunk_id])

        if self.checkpoint_manager is not None and recovery_report is not None:
            newly_generated = len(all_records) - len(reused_records)
            recovery_report.newly_generated = max(0, newly_generated)
            recovery_report.deferred_records = skipped_records
            recovery_report.quarantined_records = len(all_failures) - skipped_records
            recovery_report.final_completed = len(all_records)
            self.checkpoint_manager.write_manifest()

        total_ms = (time.perf_counter() - t_start) * 1000.0
        avg_latency = (total_req_latency / total_api_requests) if total_api_requests > 0 else 0.0
        est_tokens = sum(it.estimated_token_count for it in unique_items)
        batch_latencies = [round(res.latency_ms, 2) for res in results]
        eps = round(len(all_records) / (total_ms / 1000.0), 2) if total_ms > 0 else 0.0
        actual_api_count = total_api_requests if self.execution_mode == "live" else 0
        mock_api_count = total_api_requests if self.execution_mode == "offline_mocked" else 0

        report = BatchProcessingReport(
            execution_mode=self.execution_mode,
            is_valid=len(all_failures) == 0 and len(all_records) == len(chunks),
            total_input_chunks=len(chunks),
            unique_embedding_inputs=len(unique_items),
            reused_embedding_inputs=reused_count,
            total_planned_batches=len(batches),
            completed_batches=completed_batches,
            failed_batches=failed_batches,
            successful_embeddings=len(all_records),
            failed_embeddings=len(all_failures) - skipped_records,
            skipped_records=skipped_records,
            retry_attempts=retry_attempts,
            actual_api_request_count=actual_api_count,
            mock_provider_request_count=mock_api_count,
            total_provider_invocation_count=total_api_requests,
            estimated_input_tokens=est_tokens,
            provider_reported_tokens=None,
            total_processing_time_ms=round(total_ms, 2),
            individual_batch_latencies_ms=batch_latencies,
            average_request_latency_ms=round(avg_latency, 2),
            embeddings_per_second=eps,
            max_observed_concurrency=max_observed_concurrency,
            embedding_model=self.config.embedding_model,
            embedding_dimensions=self.config.embedding_dimensions,
            aborted_due_to_quota_or_billing=abort_event.is_set(),
            errors=[f.sanitized_error for f in all_failures[:10]],
        )
        return all_records, all_failures, report
