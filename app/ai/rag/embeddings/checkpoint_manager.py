import hashlib
import json
import logging
import os
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.schemas.checkpoint import (
    CheckpointEntry,
    CheckpointManifest,
    EmbeddingCacheEntry,
    EmbeddingCheckpoint,
    QuarantineRecord,
    RecoveryReport,
)
from app.schemas.chunk import ChunkRecord
from app.schemas.embedding import EmbeddingProviderName, EmbeddingRecord, EmbeddingTaskType

logger = logging.getLogger(__name__)

NORMALIZATION_STRATEGY = "l2_unit_norm"
SCHEMA_VERSION = "1.0.0"


class SingleWriterLockError(RuntimeError):
    """Raised when another active process holds the checkpoint writer lock."""


class CheckpointManager:
    """Atomic checkpoint, model-aware embedding cache, and quarantine manager."""

    def __init__(
        self,
        checkpoint_dir: Path | str = Path("data/embeddings/checkpoints"),
        cache_dir: Path | str = Path("data/embeddings/cache"),
        quarantine_dir: Path | str = Path("data/embeddings/quarantine"),
        provider: EmbeddingProviderName = "gemini",
        model: str = "gemini-embedding-001",
        dimensions: int = 768,
        task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
        normalization_strategy: str = NORMALIZATION_STRATEGY,
        schema_version: str = SCHEMA_VERSION,
        enable_cache: bool = True,
        execution_mode: str = "live",
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.cache_dir = Path(cache_dir)
        self.quarantine_dir = Path(quarantine_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)

        self.provider = provider
        self.model = model
        self.dimensions = dimensions
        self.task_type = task_type
        self.normalization_strategy = normalization_strategy
        self.schema_version = schema_version
        self.enable_cache = enable_cache
        self.execution_mode = execution_mode

        self.checkpoint_file = self.checkpoint_dir / "embedding_checkpoint.json"
        self.manifest_file = self.checkpoint_dir / "checkpoint_manifest.json"
        self.lock_file = self.checkpoint_dir / "checkpoint.lock"
        self._lock_acquired = False

        self.checkpoint: EmbeddingCheckpoint | None = None
        self.corrupted_checkpoint_recovered = 0

    @staticmethod
    def _is_pid_running(pid: int) -> bool:
        if pid <= 0:
            return False
        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def acquire_writer_lock(self) -> None:
        """Acquire exclusive single-writer lock file, recovering stale locks from dead PIDs."""
        if self._lock_acquired:
            return
        for _ in range(2):
            try:
                fd = os.open(str(self.lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(f"pid={os.getpid()} acquired_at={self._now_iso()}\n")
                self._lock_acquired = True
                return
            except FileExistsError:
                stale = False
                try:
                    content = self.lock_file.read_text(encoding="utf-8")
                    m = re.search(r"pid=(\d+)", content)
                    if m and not self._is_pid_running(int(m.group(1))):
                        stale = True
                except OSError:
                    stale = False

                if stale:
                    try:
                        self.lock_file.unlink()
                        logger.warning("Removed stale checkpoint lock from terminated process: %s", self.lock_file)
                        continue
                    except OSError:
                        pass
                raise SingleWriterLockError(
                    f"Checkpoint writer lock already held: {self.lock_file}"
                ) from None

    def release_writer_lock(self) -> None:
        """Release exclusive single-writer lock file."""
        if self._lock_acquired and self.lock_file.exists():
            try:
                self.lock_file.unlink()
            except OSError:
                pass
        self._lock_acquired = False

    def __enter__(self) -> "CheckpointManager":
        self.acquire_writer_lock()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.release_writer_lock()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _atomic_write_text(target: Path, content: str) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)

    def build_cache_key(self, embedding_text_hash: str) -> str:
        """Build mode-, model-, dimension-, task-, normalization-, and schema-aware cache key."""
        raw_key = "|".join(
            [
                self.execution_mode,
                self.provider,
                self.model,
                str(self.dimensions),
                self.task_type,
                self.normalization_strategy,
                self.schema_version,
                embedding_text_hash,
            ]
        )
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def _cache_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def load_or_init_checkpoint(self) -> EmbeddingCheckpoint:
        """Load and validate existing checkpoint, quarantining corrupted files if found."""
        now = self._now_iso()
        if self.checkpoint_file.exists():
            try:
                loaded = EmbeddingCheckpoint.model_validate_json(
                    self.checkpoint_file.read_text(encoding="utf-8")
                )
                self.checkpoint = loaded
                return loaded
            except (ValidationError, ValueError, json.JSONDecodeError, OSError) as exc:
                ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup = self.checkpoint_dir / f"embedding_checkpoint.corrupted.{ts}.bak"
                shutil.move(str(self.checkpoint_file), str(backup))
                self.corrupted_checkpoint_recovered += 1
                logger.warning("Corrupted checkpoint backed up to %s (%s)", backup, type(exc).__name__)

        ckpt = EmbeddingCheckpoint(
            checkpoint_id=f"ckpt_{self.provider}_{self.dimensions}",
            schema_version=self.schema_version,
            embedding_provider=self.provider,
            embedding_model=self.model,
            embedding_dimensions=self.dimensions,
            task_type=self.task_type,
            normalization_strategy=self.normalization_strategy,
            created_at=now,
            last_updated_at=now,
            entries={},
        )
        self.checkpoint = ckpt
        self._save_checkpoint()
        return ckpt

    def _save_checkpoint(self) -> None:
        if self.checkpoint is None:
            return
        self.checkpoint.last_updated_at = self._now_iso()
        self._atomic_write_text(
            self.checkpoint_file,
            self.checkpoint.model_dump_json(indent=2) + "\n",
        )

    def get_valid_cache_entry(
        self,
        embedding_text_hash: str,
    ) -> tuple[EmbeddingCacheEntry | None, bool]:
        """Return (valid_cache_entry, was_corrupted) verifying model, dims, hash, and vector."""
        if not self.enable_cache:
            return None, False
        cache_key = self.build_cache_key(embedding_text_hash)
        path = self._cache_path(cache_key)
        if not path.exists():
            return None, False

        try:
            entry = EmbeddingCacheEntry.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValidationError, ValueError, json.JSONDecodeError, OSError):
            return None, True

        if (
            entry.cache_key != cache_key
            or entry.embedding_provider != self.provider
            or entry.embedding_model != self.model
            or entry.embedding_dimensions != self.dimensions
            or entry.task_type != self.task_type
            or entry.normalization_strategy != self.normalization_strategy
            or entry.embedding_text_hash != embedding_text_hash
            or entry.schema_version != self.schema_version
        ):
            return None, True

        return entry, False

    def save_cache_entry(self, record: EmbeddingRecord) -> str:
        """Persist validated vector to local cache atomically and return cache_key."""
        cache_key = self.build_cache_key(record.embedding_text_hash)
        entry = EmbeddingCacheEntry(
            cache_key=cache_key,
            embedding_provider=record.embedding_provider,
            embedding_model=record.embedding_model,
            embedding_dimensions=record.embedding_dimensions,
            task_type=record.task_type,
            normalization_strategy=self.normalization_strategy,
            embedding_text_hash=record.embedding_text_hash,
            schema_version=self.schema_version,
            embedding=record.embedding,
            token_count=record.token_count,
            token_count_method=record.token_count_method,
            created_at=self._now_iso(),
        )
        if self.enable_cache:
            self._atomic_write_text(
                self._cache_path(cache_key),
                entry.model_dump_json(indent=2) + "\n",
            )
        return cache_key

    def plan_resume(
        self, chunks: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[EmbeddingRecord], RecoveryReport]:
        """Reconcile chunks against checkpoint & cache, recovering interrupted or corrupted state."""
        ckpt = self.load_or_init_checkpoint()
        initially_completed = 0
        recovered_interrupted = 0
        cache_hits = 0
        cache_misses = 0
        corrupted_cache = 0

        pending_chunks: list[dict[str, Any]] = []
        reused_records: list[EmbeddingRecord] = []

        for raw in chunks:
            chunk = ChunkRecord.model_validate(raw)
            existing = ckpt.entries.get(chunk.chunk_id)

            if existing is not None and existing.processing_status == "processing":
                recovered_interrupted += 1
                existing.processing_status = "pending"
                existing.last_updated_at = self._now_iso()

            if existing is not None and existing.processing_status == "completed":
                initially_completed += 1

            # Check model-aware cache by current chunk hash
            cached, was_corrupted = self.get_valid_cache_entry(chunk.embedding_text_hash)
            if was_corrupted:
                corrupted_cache += 1

            if cached is not None:
                cache_hits += 1
                # Rebuild current EmbeddingRecord metadata (handles non-embedding metadata refresh)
                reused_records.append(
                    EmbeddingRecord(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        source_record_id=chunk.source_record_id,
                        embedding_text_hash=chunk.embedding_text_hash,
                        embedding=cached.embedding,
                        embedding_provider=cached.embedding_provider,
                        embedding_model=cached.embedding_model,
                        embedding_dimensions=cached.embedding_dimensions,
                        task_type=cached.task_type,
                        token_count=cached.token_count,
                        token_count_method=cached.token_count_method,
                        review_status=chunk.review_status,
                        visibility=chunk.visibility,
                    )
                )
                ckpt.entries[chunk.chunk_id] = CheckpointEntry(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source_record_id=chunk.source_record_id,
                    embedding_text_hash=chunk.embedding_text_hash,
                    parent_document_hash=chunk.parent_document_hash,
                    embedding_provider=self.provider,
                    embedding_model=self.model,
                    embedding_dimensions=self.dimensions,
                    task_type=self.task_type,
                    normalization_strategy=self.normalization_strategy,
                    processing_status="completed",
                    db_ingested=existing.db_ingested if existing else False,
                    attempt_count=existing.attempt_count if existing else 1,
                    cache_key=cached.cache_key,
                    last_updated_at=self._now_iso(),
                    review_status=chunk.review_status,
                    visibility=chunk.visibility,
                    schema_version=self.schema_version,
                )
            else:
                cache_misses += 1
                pending_chunks.append(raw)
                ckpt.entries[chunk.chunk_id] = CheckpointEntry(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source_record_id=chunk.source_record_id,
                    embedding_text_hash=chunk.embedding_text_hash,
                    parent_document_hash=chunk.parent_document_hash,
                    embedding_provider=self.provider,
                    embedding_model=self.model,
                    embedding_dimensions=self.dimensions,
                    task_type=self.task_type,
                    normalization_strategy=self.normalization_strategy,
                    processing_status="pending",
                    attempt_count=existing.attempt_count if existing else 0,
                    cache_key=None,
                    last_updated_at=self._now_iso(),
                    review_status=chunk.review_status,
                    visibility=chunk.visibility,
                    schema_version=self.schema_version,
                )

        self._save_checkpoint()
        report = RecoveryReport(
            total_input_chunks=len(chunks),
            initially_completed=initially_completed,
            recovered_interrupted=recovered_interrupted,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            corrupted_cache_detected=corrupted_cache,
            corrupted_checkpoint_recovered=self.corrupted_checkpoint_recovered,
            newly_generated=0,
            avoided_provider_invocations=cache_hits,
            deferred_records=0,
            quarantined_records=0,
            final_completed=len(reused_records),
            checkpoint_integrity_status=(
                "recovered_from_corruption" if self.corrupted_checkpoint_recovered > 0 else "valid"
            ),
        )
        return pending_chunks, reused_records, report

    def mark_processing(self, chunk_ids: list[str]) -> None:
        if self.checkpoint is None:
            return
        now = self._now_iso()
        for cid in chunk_ids:
            if cid in self.checkpoint.entries:
                self.checkpoint.entries[cid].processing_status = "processing"
                self.checkpoint.entries[cid].last_updated_at = now
        self._save_checkpoint()

    def persist_completed_records(self, records: list[EmbeddingRecord]) -> None:
        """Persist vectors to cache BEFORE marking checkpoint entries completed."""
        if self.checkpoint is None:
            return
        now = self._now_iso()
        for rec in records:
            cache_key = self.save_cache_entry(rec)
            entry = self.checkpoint.entries.get(rec.chunk_id)
            if entry is not None:
                entry.processing_status = "completed"
                entry.attempt_count = max(1, entry.attempt_count + 1)
                entry.cache_key = cache_key
                entry.sanitized_failure_classification = None
                entry.last_updated_at = now
        self._save_checkpoint()

    def record_failure(
        self,
        chunk_id: str,
        document_id: str,
        embedding_text_hash: str,
        error_type: str,
        sanitized_error: str,
        status: str,
        attempt_count: int,
        review_status: Any,
        visibility: Any,
    ) -> None:
        """Record deferred or permanently failed chunk; quarantine permanent failures."""
        now = self._now_iso()
        if self.checkpoint is not None and chunk_id in self.checkpoint.entries:
            entry = self.checkpoint.entries[chunk_id]
            entry.processing_status = status  # type: ignore[assignment]
            entry.attempt_count = attempt_count
            entry.sanitized_failure_classification = error_type
            entry.last_updated_at = now
            self._save_checkpoint()

        if status == "permanently_failed":
            qrec = QuarantineRecord(
                quarantine_id=f"quar_{chunk_id}",
                chunk_id=chunk_id,
                document_id=document_id,
                embedding_text_hash=embedding_text_hash,
                processing_status="permanently_failed",
                attempt_count=max(1, attempt_count),
                error_type=error_type,
                sanitized_error=sanitized_error,
                quarantined_at=now,
                review_status=review_status,
                visibility=visibility,
            )
            self._atomic_write_text(
                self.quarantine_dir / f"{chunk_id}.json",
                qrec.model_dump_json(indent=2) + "\n",
            )

    def mark_db_ingested(self, chunk_ids: list[str]) -> None:
        """Mark checkpoint entries as committed to Supabase."""
        if self.checkpoint is None or not chunk_ids:
            return
        now = self._now_iso()
        for cid in chunk_ids:
            if cid in self.checkpoint.entries:
                self.checkpoint.entries[cid].db_ingested = True
                self.checkpoint.entries[cid].last_updated_at = now
        self._save_checkpoint()

    def reconcile_db_ingested(self, existing_db_hashes: dict[str, str]) -> int:
        """Reconcile checkpoint db_ingested flags against existing Supabase embeddings."""
        if self.checkpoint is None:
            self.load_or_init_checkpoint()
        assert self.checkpoint is not None
        now = self._now_iso()
        reconciled = 0
        for cid, entry in self.checkpoint.entries.items():
            if existing_db_hashes.get(cid) == entry.embedding_text_hash:
                if not entry.db_ingested:
                    entry.db_ingested = True
                    entry.last_updated_at = now
                reconciled += 1
        if reconciled:
            self._save_checkpoint()
        return reconciled

    def write_manifest(self, db_ingested: bool | None = None) -> CheckpointManifest:
        """Write summary manifest reflecting whether all entries are DB-ingested."""
        if self.checkpoint is None:
            self.load_or_init_checkpoint()
        assert self.checkpoint is not None
        counts = dict(Counter(e.processing_status for e in self.checkpoint.entries.values()))
        cache_count = len(list(self.cache_dir.glob("*.json")))
        quar_count = len(list(self.quarantine_dir.glob("*.json")))
        all_db_ingested = (
            db_ingested
            if db_ingested is not None
            else (
                bool(self.checkpoint.entries)
                and all(e.db_ingested for e in self.checkpoint.entries.values())
            )
        )
        manifest = CheckpointManifest(
            checkpoint_id=self.checkpoint.checkpoint_id,
            total_entries=len(self.checkpoint.entries),
            status_counts=counts,
            cache_entries_count=cache_count,
            quarantined_count=quar_count,
            last_updated_at=self._now_iso(),
            db_ingested=all_db_ingested,
        )
        self._atomic_write_text(
            self.manifest_file,
            manifest.model_dump_json(indent=2) + "\n",
        )
        return manifest
