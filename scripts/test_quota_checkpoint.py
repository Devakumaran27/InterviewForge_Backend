import asyncio
import hashlib
import json
import logging
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.embeddings.batch_processor import BatchProcessor
from app.ai.rag.embeddings.checkpoint_manager import CheckpointManager
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.config import Settings
from app.schemas.batch import BatchConfiguration
from app.schemas.quota import QuotaConfiguration

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class _OfflineMockModels:
    async def embed_content(self, model: str, contents: list[str] | str, config: object) -> SimpleNamespace:
        texts = [contents] if isinstance(contents, str) else list(contents)
        embs = []
        for t in texts:
            d = hashlib.sha256(t.encode("utf-8")).digest()
            embs.append(SimpleNamespace(values=[((d[i % 32] / 255.0) + 0.01) for i in range(768)]))
        return SimpleNamespace(embeddings=embs)


class _OfflineMockClient:
    def __init__(self) -> None:
        self.aio = SimpleNamespace(models=_OfflineMockModels())


async def run_smoke_test() -> int:
    q_path = Path("data/chunks/question_chunks.json")
    r_path = Path("data/chunks/resource_chunks.json")
    if not q_path.exists() or not r_path.exists():
        logger.error("Chunk files missing; run scripts/generate_chunks.py first.")
        return 1

    chunks = json.loads(q_path.read_text(encoding="utf-8")) + json.loads(r_path.read_text(encoding="utf-8"))
    mock_settings = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="AIzaOfflineMockKey123456789012345678",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        service = GeminiEmbeddingService(settings=mock_settings, client=_OfflineMockClient())

        # Phase A: Process 6 batches of 16 (96 chunks) and simulate interruption
        qm1 = QuotaManager(
            QuotaConfiguration(rpm_limit=100, tpm_limit=100000, rpd_limit=200, safety_margin=0.0),
            quota_dir=tmp_path / "quota",
        )
        cm1 = CheckpointManager(
            checkpoint_dir=tmp_path / "ckpt",
            cache_dir=tmp_path / "cache",
            quarantine_dir=tmp_path / "quar",
        )
        proc1 = BatchProcessor(
            provider=service,
            config=BatchConfiguration(batch_size=16, max_concurrency=1, max_retries=0, max_api_requests=6),
            execution_mode="offline_mocked",
            quota_manager=qm1,
            checkpoint_manager=cm1,
        )
        recs1, fails1, rep1 = await proc1.process_chunks(chunks)

        # Phase B: Reinitialize managers and resume remaining 34 chunks
        qm2 = QuotaManager(
            QuotaConfiguration(rpm_limit=100, tpm_limit=100000, rpd_limit=200, safety_margin=0.0),
            quota_dir=tmp_path / "quota",
        )
        cm2 = CheckpointManager(
            checkpoint_dir=tmp_path / "ckpt",
            cache_dir=tmp_path / "cache",
            quarantine_dir=tmp_path / "quar",
        )
        proc2 = BatchProcessor(
            provider=service,
            config=BatchConfiguration(batch_size=16, max_concurrency=2, max_retries=0),
            execution_mode="offline_mocked",
            quota_manager=qm2,
            checkpoint_manager=cm2,
        )
        recs2, fails2, rep2 = await proc2.process_chunks(chunks)
        rec_rep = proc2.last_recovery_report

        report_payload = {
            "execution_mode": "offline_mocked",
            "total_input_chunks": len(chunks),
            "initial_phase": {
                "initially_completed": len(recs1),
                "deferred_after_interruption": len(fails1),
                "mock_provider_invocations": rep1.mock_provider_request_count,
                "actual_external_api_requests": rep1.actual_api_request_count,
                "quota_reservations": proc1.last_quota_reservations,
            },
            "resumed_phase": {
                "recovered_records": rec_rep.recovered_interrupted if rec_rep else 0,
                "cache_hits": rec_rep.cache_hits if rec_rep else 0,
                "cache_misses": rec_rep.cache_misses if rec_rep else 0,
                "newly_generated_mocked_embeddings": rec_rep.newly_generated if rec_rep else 0,
                "avoided_embedding_inputs": rec_rep.avoided_provider_invocations if rec_rep else 0,
                "avoided_batch_provider_invocations": rep1.mock_provider_request_count if rec_rep and rec_rep.avoided_provider_invocations > 0 else 0,
                "actual_external_api_requests": rep2.actual_api_request_count,
                "mock_provider_invocations": rep2.mock_provider_request_count,
                "retry_attempts": rep2.retry_attempts,
                "quota_reservations": proc2.last_quota_reservations,
                "deferred_records": rec_rep.deferred_records if rec_rep else 0,
                "quarantined_records": rec_rep.quarantined_records if rec_rep else 0,
                "checkpoint_integrity_status": rec_rep.checkpoint_integrity_status if rec_rep else "unknown",
                "final_completed_records": len(recs2),
                "final_completion_status": "completed" if len(recs2) == len(chunks) and len(fails2) == 0 else "incomplete",
            },
        }

    out_path = Path("data/reports/quota_checkpoint_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Quota/Checkpoint recovery smoke test: initial=%d, cache_hits=%d, newly_generated=%d, final=%d/%d, actual_api=%d",
        report_payload["initial_phase"]["initially_completed"],
        report_payload["resumed_phase"]["cache_hits"],
        report_payload["resumed_phase"]["newly_generated_mocked_embeddings"],
        report_payload["resumed_phase"]["final_completed_records"],
        report_payload["total_input_chunks"],
        report_payload["resumed_phase"]["actual_external_api_requests"],
    )
    return 0 if report_payload["resumed_phase"]["final_completion_status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run_smoke_test()))
