import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.ai.rag.chunking import compute_sha256
from app.ai.rag.embeddings.checkpoint_manager import CheckpointManager, SingleWriterLockError
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.config import Settings
from app.schemas.ingestion import IngestionConfiguration
from app.schemas.quota import QuotaConfiguration
from app.services.ingestion_service import IngestionService


class _FakeClock:
    def __init__(self) -> None:
        self.mono = 100.0
        self.utc = datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc)

    def monotonic(self) -> float:
        return self.mono

    def utc_now(self) -> datetime:
        return self.utc

    async def sleep(self, seconds: float) -> None:
        self.mono += seconds


class _MockModels:
    def __init__(self) -> None:
        self.calls = 0

    async def embed_content(self, model: str, contents: list[str] | str, config: object) -> SimpleNamespace:
        self.calls += 1
        texts = [contents] if isinstance(contents, str) else list(contents)
        embs = []
        for t in texts:
            d = hashlib.sha256(t.encode("utf-8")).digest()
            embs.append(SimpleNamespace(values=[((d[i % 32] / 255.0) + 0.01) for i in range(768)]))
        return SimpleNamespace(embeddings=embs)


class _MockClient:
    def __init__(self, models: _MockModels) -> None:
        self.aio = SimpleNamespace(models=models)


class _InMemoryDBConn:
    """Simulated async DB connection supporting transaction(), rollback, and existing-hash lookup."""

    def __init__(self, fail_on_ingest: bool = False) -> None:
        self.fail_on_ingest = fail_on_ingest
        self.committed_counts: dict[str, int] = {}
        self.existing_hashes: dict[str, str] = {}
        self.audit_runs: list[dict] = []

    class _Tx:
        def __init__(self, parent) -> None:
            self.parent = parent

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            if exc_type is not None:
                return False
            return True

    def transaction(self):
        return self._Tx(self)

    async def commit(self):
        pass


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="offline-test-key-not-real",
    )


def test_dry_run_makes_zero_api_or_db_calls(tmp_path: Path) -> None:
    svc = IngestionService(IngestionConfiguration(mode="dry_run"))
    res = asyncio.run(svc.run(report_path=tmp_path / "dry.json"))
    assert res.execution_mode == "dry_run"
    assert res.status == "completed"
    assert res.actual_external_api_requests == 0
    assert res.plan.total_chunks == 130
    assert res.plan.planned_initial_batch_requests == 9


def _run_ingestion_step(
    svc: IngestionService,
    *,
    provider: GeminiEmbeddingService,
    qm: QuotaManager,
    cm: CheckpointManager,
    conn: _InMemoryDBConn,
    report_path: Path,
    ingest_side_effect: Exception | None = None,
) -> object:
    tx_mock = AsyncMock(side_effect=ingest_side_effect) if ingest_side_effect else AsyncMock(return_value={"rag_embeddings": 130})
    with (
        patch.object(svc.pipeline, "fetch_existing_db_embedding_hashes", new=AsyncMock(return_value={})),
        patch.object(svc.pipeline, "ingest_bundle_in_transaction", new=tx_mock),
    ):
        return asyncio.run(
            svc.run(
                provider=provider, quota_manager=qm, checkpoint_manager=cm,
                conn=conn, report_path=report_path,  # type: ignore[arg-type]
            )
        )


def test_scenarios_a_to_j_recovery_and_idempotency(tmp_path: Path) -> None:
    clock = _FakeClock()
    models = _MockModels()
    provider = GeminiEmbeddingService(settings=_settings(), client=_MockClient(models))
    qm = QuotaManager(
        QuotaConfiguration(rpm_limit=100, tpm_limit=100000, rpd_limit=200, safety_margin=0.0),
        quota_dir=tmp_path / "quota", monotonic_clock=clock.monotonic, utc_clock=clock.utc_now,
        sleeper=clock.sleep, execution_mode="offline_mocked",
    )
    cm = CheckpointManager(
        checkpoint_dir=tmp_path / "ckpt", cache_dir=tmp_path / "cache",
        quarantine_dir=tmp_path / "quar", execution_mode="offline_mocked",
    )
    fake_db = _InMemoryDBConn()
    svc = IngestionService(IngestionConfiguration(mode="offline_mocked", batch_size=16, max_concurrency=2))

    res_a = _run_ingestion_step(svc, provider=provider, qm=qm, cm=cm, conn=fake_db, report_path=tmp_path / "rep_a.json")
    assert res_a.status == "completed" and res_a.db_committed is True and res_a.actual_external_api_requests == 0
    assert res_a.mock_provider_requests == 9 and models.calls == 9

    res_b = _run_ingestion_step(svc, provider=provider, qm=qm, cm=cm, conn=fake_db, report_path=tmp_path / "rep_b.json")
    assert res_b.status == "completed" and res_b.mock_provider_requests == 0 and models.calls == 9

    res_c = _run_ingestion_step(
        svc, provider=provider, qm=qm, cm=cm, conn=fake_db, report_path=tmp_path / "rep_c.json",
        ingest_side_effect=RuntimeError("DB timeout"),
    )
    assert res_c.status == "failed" and res_c.db_committed is False

    res_d = _run_ingestion_step(svc, provider=provider, qm=qm, cm=cm, conn=fake_db, report_path=tmp_path / "rep_d.json")
    assert res_d.status == "completed" and res_d.db_committed is True and models.calls == 9

    sorted((tmp_path / "cache").glob("*.json"))[0].write_text("{corrupted", encoding="utf-8")
    res_g = _run_ingestion_step(svc, provider=provider, qm=qm, cm=cm, conn=fake_db, report_path=tmp_path / "rep_g.json")
    assert res_g.status == "completed" and models.calls == 10

    cm.acquire_writer_lock()
    try:
        cm_other = CheckpointManager(
            checkpoint_dir=tmp_path / "ckpt", cache_dir=tmp_path / "cache",
            quarantine_dir=tmp_path / "quar", execution_mode="offline_mocked",
        )
        res_j = asyncio.run(svc.run(provider=provider, quota_manager=qm, checkpoint_manager=cm_other, report_path=tmp_path / "rep_j.json"))
        assert res_j.status == "failed" and res_j.failures[0].error_type == "SingleWriterLockError"
    finally:
        cm.release_writer_lock()


def test_zero_request_idempotency_and_db_ingested_reconciliation(tmp_path: Path) -> None:
    """When DB already has all 130 embeddings, max_external_api_requests=0 succeeds with 0 calls."""
    models = _MockModels()
    provider = GeminiEmbeddingService(settings=_settings(), client=_MockClient(models))
    qm = QuotaManager(
        QuotaConfiguration(rpm_limit=100, tpm_limit=100000, rpd_limit=200, safety_margin=0.0),
        quota_dir=tmp_path / "quota",
        execution_mode="offline_mocked",
    )
    cm = CheckpointManager(
        checkpoint_dir=tmp_path / "ckpt",
        cache_dir=tmp_path / "cache",
        quarantine_dir=tmp_path / "quar",
        execution_mode="offline_mocked",
    )
    svc = IngestionService(IngestionConfiguration(mode="offline_mocked", max_external_api_requests=0))
    bundle = svc.pipeline.load_and_validate_inputs()
    all_db_hashes = {c["chunk_id"]: c["embedding_text_hash"] for c in bundle["chunks"]}

    # Pre-seed checkpoint entries
    cm.plan_resume(bundle["chunks"])

    fake_db = _InMemoryDBConn()
    with patch.object(
        svc.pipeline,
        "fetch_existing_db_embedding_hashes",
        new=AsyncMock(return_value=all_db_hashes),
    ):
        res = asyncio.run(
            svc.run(
                provider=provider,
                quota_manager=qm,
                checkpoint_manager=cm,
                conn=fake_db,  # type: ignore[arg-type]
                report_path=tmp_path / "rep_zero.json",
            )
        )

    assert res.status == "completed"
    assert res.actual_external_api_requests == 0
    assert res.mock_provider_requests == 0
    assert res.db_committed is True
    assert res.checkpoint_reconciled is True
    assert models.calls == 0
    assert cm.checkpoint is not None
    assert all(e.db_ingested for e in cm.checkpoint.entries.values())
