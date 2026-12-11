import argparse
import asyncio
import hashlib
import logging
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.embeddings.checkpoint_manager import CheckpointManager
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.config import Settings, get_settings
from app.database.connection import close_db_pool, get_db_connection, init_db_pool
from app.schemas.ingestion import IngestionConfiguration
from app.schemas.quota import QuotaConfiguration
from app.services.ingestion_service import IngestionService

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


async def _run_offline_ingestion(service: IngestionService) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        mock_settings = Settings(
            _env_file=None,
            database_url="postgresql://user:pass@localhost:5432/db",
            gemini_api_key="offline-test-key-not-real",
        )
        provider = GeminiEmbeddingService(settings=mock_settings, client=_OfflineMockClient())
        qm = QuotaManager(
            QuotaConfiguration(rpm_limit=100, tpm_limit=100000, rpd_limit=200, safety_margin=0.0),
            quota_dir=tmp_path / "quota", execution_mode="offline_mocked",
        )
        cm = CheckpointManager(
            checkpoint_dir=tmp_path / "ckpt", cache_dir=tmp_path / "cache",
            quarantine_dir=tmp_path / "quar", execution_mode="offline_mocked",
        )
        result = await service.run(provider=provider, quota_manager=qm, checkpoint_manager=cm)
        logger.info(
            "OFFLINE SIMULATION: status=%s | actual_api=%d | mock_api=%d | stages=%d",
            result.status, result.actual_external_api_requests, result.mock_provider_requests, len(result.stages),
        )
        return 0 if result.status == "completed" else 1


async def _run_live_ingestion(service: IngestionService, settings: Any, args: argparse.Namespace) -> int:
    settings.require_gemini_api_key()
    provider = GeminiEmbeddingService(settings=settings)
    qm = QuotaManager(
        QuotaConfiguration(
            provider=settings.embedding_provider, model=settings.embedding_model,
            rpm_limit=settings.embedding_rpm_limit, tpm_limit=settings.embedding_tpm_limit,
            rpd_limit=settings.embedding_rpd_limit, safety_margin=settings.embedding_quota_safety_margin,
            max_wait_seconds=settings.embedding_max_quota_wait_seconds,
        ),
        quota_dir=settings.embedding_quota_dir, execution_mode="live",
    )
    cm = CheckpointManager(
        checkpoint_dir=settings.embedding_checkpoint_dir, cache_dir=settings.embedding_cache_dir,
        quarantine_dir=settings.embedding_quarantine_dir, provider=settings.embedding_provider,  # type: ignore[arg-type]
        model=settings.embedding_model, dimensions=settings.embedding_dimensions,
        enable_cache=settings.embedding_cache_enabled, execution_mode="live",
    )
    default_live = (
        Path("data/reports/ingestion_idempotency_report.json")
        if args.max_requests == 0 else Path("data/reports/ingestion_live_report.json")
    )
    live_report_path = Path(args.report_path) if args.report_path else default_live
    with cm:
        async with get_db_connection() as conn, get_db_connection() as audit_conn:
            result = await service.run(
                provider=provider, quota_manager=qm, checkpoint_manager=cm,
                conn=conn, audit_conn=audit_conn, report_path=live_report_path,
            )
            logger.info(
                "LIVE INGESTION: status=%s | actual_api=%d | db_committed=%s",
                result.status, result.actual_external_api_requests, result.db_committed,
            )
            return 0 if result.status == "completed" else 1


async def run_cli(args: argparse.Namespace) -> int:
    mode = "offline_mocked" if args.offline else ("live" if args.live else ("verify" if args.verify else "dry_run"))
    settings = get_settings()
    service = IngestionService(
        IngestionConfiguration(
            mode=mode, embedding_provider=settings.embedding_provider,  # type: ignore[arg-type]
            embedding_model=settings.embedding_model, embedding_dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size, max_concurrency=settings.embedding_max_concurrency,
            max_retries=settings.embedding_max_retries, max_external_api_requests=args.max_requests, resume=args.resume,
        )
    )
    if mode == "dry_run":
        result = await service.run()
        p = result.plan
        logger.info("DRY-RUN: fingerprint=%s... | docs=%d | chunks=%d", result.dataset_fingerprint.fingerprint_sha256[:12], p.total_documents, p.total_chunks)
        return 0
    if mode == "offline_mocked":
        return await _run_offline_ingestion(service)

    await init_db_pool()
    try:
        if mode == "verify":
            async with get_db_connection() as conn:
                result = await service.run(conn=conn, report_path=Path("data/reports/ingestion_verification_report.json"))
                logger.info("VERIFY: status=%s | valid=%s", result.status, result.verification.is_valid if result.verification else False)
                return 0 if result.status == "completed" else 1
        return await _run_live_ingestion(service, settings, args)
    finally:
        await close_db_pool()


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    parser = argparse.ArgumentParser(description="InterviewForge AI dataset & vector ingestion CLI.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Plan and fingerprint only (default).")
    group.add_argument("--offline", action="store_true", help="Run offline mocked simulation.")
    group.add_argument("--live", action="store_true", help="Run live Gemini + Supabase ingestion.")
    group.add_argument("--verify", action="store_true", help="Verify ingested database state.")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.")
    parser.add_argument("--max-requests", type=int, default=None, help="Shared external API request budget.")
    parser.add_argument("--report-path", type=str, default=None, help="Optional custom output report path.")
    args = parser.parse_args()
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    sys.exit(main())
