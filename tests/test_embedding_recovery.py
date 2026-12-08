import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ai.rag.chunking import compute_sha256
from app.ai.rag.embeddings.batch_processor import BatchProcessor
from app.ai.rag.embeddings.checkpoint_manager import CheckpointManager
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.config import Settings
from app.schemas.batch import BatchConfiguration
from app.schemas.quota import QuotaConfiguration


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


class _DeterministicMockModels:
    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call

    async def embed_content(self, model: str, contents: list[str] | str, config: object) -> SimpleNamespace:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise asyncio.CancelledError("Simulated crash before persistence")
        texts = [contents] if isinstance(contents, str) else list(contents)
        embs = []
        for t in texts:
            d = hashlib.sha256(t.encode("utf-8")).digest()
            embs.append(SimpleNamespace(values=[((d[i % 32] / 255.0) + 0.01) for i in range(768)]))
        return SimpleNamespace(embeddings=embs)


class _MockClient:
    def __init__(self, models: _DeterministicMockModels) -> None:
        self.aio = SimpleNamespace(models=models)


def _load_130_chunks() -> list[dict]:
    q = json.loads(Path("data/chunks/question_chunks.json").read_text(encoding="utf-8"))
    r = json.loads(Path("data/chunks/resource_chunks.json").read_text(encoding="utf-8"))
    return q + r


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="AIzaTestDummyKey12345678901234567890",
    )


def test_scenarios_a_c_d_e_full_130_chunk_recovery(tmp_path: Path) -> None:
    chunks = _load_130_chunks()
    assert len(chunks) == 130
    clock = _FakeClock()

    # Scenario A: Process 6 batches of 16 (96 chunks), then interrupt
    models1 = _DeterministicMockModels()
    service1 = GeminiEmbeddingService(settings=_settings(), client=_MockClient(models1))
    qm1 = QuotaManager(
        QuotaConfiguration(rpm_limit=100, tpm_limit=100000, rpd_limit=100, safety_margin=0.0),
        quota_dir=tmp_path / "quota",
        monotonic_clock=clock.monotonic,
        utc_clock=clock.utc_now,
        sleeper=clock.sleep,
    )
    cm1 = CheckpointManager(
        checkpoint_dir=tmp_path / "ckpt",
        cache_dir=tmp_path / "cache",
        quarantine_dir=tmp_path / "quar",
    )
    proc1 = BatchProcessor(
        service1,
        BatchConfiguration(batch_size=16, max_concurrency=1, max_retries=0, max_api_requests=6),
        execution_mode="offline_mocked",
        quota_manager=qm1,
        checkpoint_manager=cm1,
    )
    recs1, fails1, _rep1 = asyncio.run(proc1.process_chunks(chunks))
    assert len(recs1) == 96
    assert len(fails1) == 34

    # Resume remaining 34 chunks
    models2 = _DeterministicMockModels()
    service2 = GeminiEmbeddingService(settings=_settings(), client=_MockClient(models2))
    qm2 = QuotaManager(
        QuotaConfiguration(rpm_limit=100, tpm_limit=100000, rpd_limit=100, safety_margin=0.0),
        quota_dir=tmp_path / "quota",
        monotonic_clock=clock.monotonic,
        utc_clock=clock.utc_now,
        sleeper=clock.sleep,
    )
    cm2 = CheckpointManager(
        checkpoint_dir=tmp_path / "ckpt",
        cache_dir=tmp_path / "cache",
        quarantine_dir=tmp_path / "quar",
    )
    proc2 = BatchProcessor(
        service2,
        BatchConfiguration(batch_size=16, max_concurrency=2, max_retries=0),
        execution_mode="offline_mocked",
        quota_manager=qm2,
        checkpoint_manager=cm2,
    )
    recs2, fails2, rep2 = asyncio.run(proc2.process_chunks(chunks))
    assert len(recs2) == 130 and len(fails2) == 0
    assert proc2.last_recovery_report is not None
    assert proc2.last_recovery_report.cache_hits == 96
    assert proc2.last_recovery_report.newly_generated == 34
    assert rep2.mock_provider_request_count == 3  # ceil(34/16) = 3 batches

    # Scenario C: Corrupt 1 cached vector -> only 1 regenerated
    cache_files = sorted((tmp_path / "cache").glob("*.json"))
    cache_files[0].write_text("{corrupted", encoding="utf-8")
    models3 = _DeterministicMockModels()
    proc3 = BatchProcessor(
        GeminiEmbeddingService(settings=_settings(), client=_MockClient(models3)),
        BatchConfiguration(batch_size=16, max_concurrency=2),
        execution_mode="offline_mocked",
        checkpoint_manager=CheckpointManager(
            checkpoint_dir=tmp_path / "ckpt",
            cache_dir=tmp_path / "cache",
            quarantine_dir=tmp_path / "quar",
        ),
    )
    recs3, _, _ = asyncio.run(proc3.process_chunks(chunks))
    assert len(recs3) == 130
    assert proc3.last_recovery_report.corrupted_cache_detected == 1
    assert proc3.last_recovery_report.newly_generated == 1

    # Scenario D: Modify 1 chunk's embedding_text & hash -> old embedding not reused
    modified_chunks = list(chunks)
    c0 = dict(modified_chunks[0])
    c0["embedding_text"] = c0["embedding_text"] + " [UPDATED]"
    c0["embedding_text_hash"] = compute_sha256(c0["embedding_text"])
    modified_chunks[0] = c0
    models4 = _DeterministicMockModels()
    proc4 = BatchProcessor(
        GeminiEmbeddingService(settings=_settings(), client=_MockClient(models4)),
        BatchConfiguration(batch_size=16, max_concurrency=2),
        execution_mode="offline_mocked",
        checkpoint_manager=CheckpointManager(
            checkpoint_dir=tmp_path / "ckpt",
            cache_dir=tmp_path / "cache",
            quarantine_dir=tmp_path / "quar",
        ),
    )
    recs4, _, _ = asyncio.run(proc4.process_chunks(modified_chunks))
    assert len(recs4) == 130
    assert proc4.last_recovery_report.cache_hits == 129
    assert proc4.last_recovery_report.newly_generated == 1

    # Scenario E: Change dimensions -> incompatible cache rejected
    models5 = _DeterministicMockModels()
    proc5 = BatchProcessor(
        GeminiEmbeddingService(settings=_settings(), client=_MockClient(models5)),
        BatchConfiguration(batch_size=16, max_concurrency=2),
        execution_mode="offline_mocked",
        checkpoint_manager=CheckpointManager(
            checkpoint_dir=tmp_path / "ckpt",
            cache_dir=tmp_path / "cache",
            quarantine_dir=tmp_path / "quar",
            dimensions=512,
        ),
    )
    pending5, reused5, _ = proc5.checkpoint_manager.plan_resume(chunks[:5])
    assert len(pending5) == 5 and len(reused5) == 0


def test_scenario_b_and_f_cancellation_and_quota_exhaustion(tmp_path: Path) -> None:
    chunks = _load_130_chunks()[:32]
    clock = _FakeClock()

    # Scenario B: Cancellation after request starts -> not marked completed
    cm_b = CheckpointManager(checkpoint_dir=tmp_path / "ckpt_b", cache_dir=tmp_path / "cache_b", quarantine_dir=tmp_path / "quar_b")
    proc_b = BatchProcessor(
        GeminiEmbeddingService(settings=_settings(), client=_MockClient(_DeterministicMockModels(fail_on_call=2))),
        BatchConfiguration(batch_size=16, max_concurrency=1),
        execution_mode="offline_mocked",
        checkpoint_manager=cm_b,
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(proc_b.process_chunks(chunks))

    pending_b, reused_b, rep_b = cm_b.plan_resume(chunks)
    assert len(reused_b) == 16
    assert len(pending_b) == 16
    assert rep_b.recovered_interrupted == 16

    # Scenario F: Quota exhaustion defers remaining while keeping completed intact
    qm_f = QuotaManager(
        QuotaConfiguration(rpm_limit=10, tpm_limit=100000, rpd_limit=1, safety_margin=0.0),
        quota_dir=tmp_path / "quota_f",
        monotonic_clock=clock.monotonic,
        utc_clock=clock.utc_now,
        sleeper=clock.sleep,
    )
    cm_f = CheckpointManager(checkpoint_dir=tmp_path / "ckpt_f", cache_dir=tmp_path / "cache_f", quarantine_dir=tmp_path / "quar_f")
    proc_f = BatchProcessor(
        GeminiEmbeddingService(settings=_settings(), client=_MockClient(_DeterministicMockModels())),
        BatchConfiguration(batch_size=16, max_concurrency=1, max_retries=0),
        execution_mode="offline_mocked",
        quota_manager=qm_f,
        checkpoint_manager=cm_f,
    )
    recs_f, fails_f, rep_f = asyncio.run(proc_f.process_chunks(chunks))
    assert len(recs_f) == 16
    assert len(fails_f) == 16
    assert rep_f.aborted_due_to_quota_or_billing is True
    assert proc_f.last_recovery_report.deferred_records == 16
