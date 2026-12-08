import argparse
import asyncio
import hashlib
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.ai.rag.evaluation.evaluator import RetrievalEvaluator
from app.config import Settings, get_settings
from app.database.connection import close_db_pool, get_db_connection, init_db_pool
from app.database.vector_store import VectorStore
from app.schemas.quota import QuotaConfiguration
from app.schemas.retrieval import RetrievalConfiguration
from app.schemas.retrieval_evaluation import (
    FrozenCalibrationArtifact,
    RetrievalEvaluationConfiguration,
    RetrievalEvaluationReport,
)
from app.services.retrieval_service import RetrievalService

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _deterministic_vec(text: str, seed: int = 42, dims: int = 768) -> list[float]:
    digest = hashlib.sha256(f"{seed}|{text}".encode("utf-8")).digest()
    raw = [((digest[i % 32] / 255.0) + 0.01) for i in range(dims)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class _OfflineModels:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    async def embed_content(self, model: str, contents: list[str] | str, config: object) -> SimpleNamespace:
        texts = [contents] if isinstance(contents, str) else list(contents)
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=_deterministic_vec(t, seed=self.seed)) for t in texts]
        )


class _OfflineClient:
    def __init__(self, seed: int = 42) -> None:
        self.aio = SimpleNamespace(models=_OfflineModels(seed=seed))


class _DummyConn:
    pass


def _load_offline_rows(seed: int) -> list[dict]:
    q_chunks = json.loads(Path("data/chunks/question_chunks.json").read_text(encoding="utf-8"))
    r_chunks = json.loads(Path("data/chunks/resource_chunks.json").read_text(encoding="utf-8"))
    questions = {
        q["question_id"]: q
        for q in json.loads(Path("data/processed/mvp_questions.json").read_text(encoding="utf-8"))
    }
    resources = {
        r["resource_id"]: r
        for r in json.loads(Path("data/processed/mvp_learning_resources.json").read_text(encoding="utf-8"))
    }

    rows: list[dict] = []
    for ch in q_chunks:
        q = questions[ch["source_record_id"]]
        rows.append(
            {
                "chunk_id": ch["chunk_id"],
                "document_id": ch["document_id"],
                "source_record_id": ch["source_record_id"],
                "document_type": ch["document_type"],
                "title": q["question_text"][:80],
                "content": ch["content"],
                "domain": ch["domain"],
                "skill": ch["skill"],
                "difficulty": ch["difficulty"],
                "role_tags": ch["role_tags"],
                "review_status": ch["review_status"],
                "visibility": ch["visibility"],
                "token_count": ch["token_count"],
                "embedding_model": "gemini-embedding-001",
                "embedding_dimensions": 768,
                "embedding": _deterministic_vec(ch["embedding_text"], seed=seed),
                "question_id": q["question_id"],
                "resource_id": None,
                "qb_question_text": q["question_text"],
                "qb_reference_answer": q["reference_answer"],
                "qb_expected_concepts": q["expected_concepts"],
                "qb_follow_up_hints": q["follow_up_hints"],
            }
        )
    for ch in r_chunks:
        r = resources[ch["source_record_id"]]
        rows.append(
            {
                "chunk_id": ch["chunk_id"],
                "document_id": ch["document_id"],
                "source_record_id": ch["source_record_id"],
                "document_type": ch["document_type"],
                "title": r["title"],
                "content": ch["content"],
                "domain": ch["domain"],
                "skill": ch["skill"],
                "difficulty": ch["difficulty"],
                "role_tags": ch["role_tags"],
                "review_status": ch["review_status"],
                "visibility": ch["visibility"],
                "token_count": ch["token_count"],
                "embedding_model": "gemini-embedding-001",
                "embedding_dimensions": 768,
                "embedding": _deterministic_vec(ch["embedding_text"], seed=seed),
                "question_id": None,
                "resource_id": r["resource_id"],
                "res_title": r["title"],
                "res_url": r["url"],
                "res_resource_type": r["resource_type"],
                "res_cost": r["cost"],
                "res_description": ch["content"][:200],
            }
        )
    return rows


async def run_offline(
    split: str | None,
    top_k_values: list[int],
    report_path: Path,
    seed: int,
) -> int:
    rows = _load_offline_rows(seed=seed)

    async def _mock_search(
        conn,
        query_vector,
        embedding_provider,
        embedding_model,
        embedding_dimensions,
        document_config_hash,
        required_visibility,
        top_k=5,
        domain=None,
        skill=None,
        difficulty=None,
        role_tags=None,
        document_type=None,
        review_status=None,
        excluded_question_ids=None,
        min_similarity=None,
    ):
        excl = set(excluded_question_ids or [])
        matches = []
        for r in rows:
            if r["visibility"] != required_visibility:
                continue
            if document_type and r["document_type"] != document_type:
                continue
            if domain and r["domain"].lower() != domain.lower():
                continue
            if skill and r["skill"].lower() != skill.lower():
                continue
            if difficulty and r["difficulty"].lower() != difficulty.lower():
                continue
            if role_tags and not ({x.lower() for x in r["role_tags"]} & {x.lower() for x in role_tags}):
                continue
            if review_status and r["review_status"] != review_status:
                continue
            if r.get("question_id") and r["question_id"] in excl:
                continue
            sim = max(-1.0, min(1.0, sum(a * b for a, b in zip(query_vector, r["embedding"]))))
            if min_similarity is not None and sim < min_similarity:
                continue
            item = dict(r)
            item["similarity"] = round(sim, 6)
            item["cosine_distance"] = round(max(0.0, 1.0 - sim), 6)
            matches.append(item)
        matches.sort(key=lambda x: (x["cosine_distance"], x["chunk_id"]))
        return matches[:top_k]

    mock_settings = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="AIzaOfflineMockKey123456789012345678",
    )
    provider = GeminiEmbeddingService(settings=mock_settings, client=_OfflineClient(seed=seed))
    ret_svc = RetrievalService(RetrievalConfiguration(execution_mode="offline_mocked", top_k=5, max_top_k=20))
    eval_cfg = RetrievalEvaluationConfiguration(
        top_k_values=top_k_values,
        max_k=max(top_k_values),
        execution_mode="offline_mocked",
        max_external_api_requests=0,
        seed=seed,
    )
    evaluator = RetrievalEvaluator(ret_svc, eval_cfg)
    dataset = evaluator.load_and_validate_benchmark()

    with patch.object(VectorStore, "search_similar_chunks", side_effect=_mock_search):
        report = await evaluator.evaluate(
            dataset=dataset,
            conn=_DummyConn(),  # type: ignore[arg-type]
            provider=provider,
            split_filter=None if split == "all" else split,
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    m5 = report.top_k_comparison.get("5") or next(iter(report.top_k_comparison.values()))
    logger.info(
        "OFFLINE EVALUATION COMPLETE: queries=%d | dev=%d | held_out=%d | filter_compliance=%.2f | leakage=%.2f | api_calls=%d -> %s",
        report.split_counts["total"],
        report.split_counts["dev"],
        report.split_counts["held_out"],
        m5.filter_compliance_rate,
        m5.restricted_data_leakage_rate,
        report.external_api_requests,
        report_path,
    )
    return 0


async def run_live(
    split: str | None,
    top_k_values: list[int],
    max_requests: int,
    report_path: Path | None,
    seed: int,
) -> int:
    if max_requests < 1 or max_requests > 30:
        raise ValueError("Live evaluation --max-requests must be between 1 and 30.")
    if split == "dev" and max_requests > 20:
        raise ValueError("Development live evaluation --max-requests must not exceed 20.")
    if split == "held_out" and max_requests > 10:
        raise ValueError("Held-out live evaluation --max-requests must not exceed 10.")

    settings = get_settings()
    settings.require_gemini_api_key()
    provider = GeminiEmbeddingService(settings=settings)
    qm = QuotaManager(
        QuotaConfiguration(
            provider=settings.embedding_provider,
            model=settings.embedding_model,
            rpm_limit=settings.embedding_rpm_limit,
            tpm_limit=settings.embedding_tpm_limit,
            rpd_limit=settings.embedding_rpd_limit,
            safety_margin=settings.embedding_quota_safety_margin,
            max_wait_seconds=settings.embedding_max_quota_wait_seconds,
        ),
        quota_dir=settings.embedding_quota_dir,
        execution_mode="live",
    )
    ret_svc = RetrievalService(
        RetrievalConfiguration(
            top_k=5,
            max_top_k=20,
            embedding_provider=settings.embedding_provider,  # type: ignore[arg-type]
            embedding_model=settings.embedding_model,
            embedding_dimensions=settings.embedding_dimensions,
            max_query_api_requests=max_requests,
            execution_mode="live",
        )
    )
    eval_cfg = RetrievalEvaluationConfiguration(
        top_k_values=top_k_values,
        max_k=max(top_k_values),
        execution_mode="live",
        max_external_api_requests=max_requests,
        seed=seed,
    )
    evaluator = RetrievalEvaluator(ret_svc, eval_cfg)
    dataset = evaluator.load_and_validate_benchmark()
    bench_fp = evaluator.compute_benchmark_fingerprint()

    cal_path = Path("data/reports/retrieval_threshold_calibration_report.json")
    frozen_thr: float | None = None
    has_frozen_thr = False

    if split == "held_out":
        if not cal_path.exists():
            raise RuntimeError(
                f"Frozen development calibration artifact not found at {cal_path}. Run --split dev first."
            )
        cal = FrozenCalibrationArtifact.model_validate_json(cal_path.read_text(encoding="utf-8"))
        if cal.benchmark_fingerprint != bench_fp:
            raise RuntimeError("Benchmark fingerprint mismatch against frozen development calibration artifact.")
        frozen_thr = cal.selected_threshold
        has_frozen_thr = True
        logger.info("Loaded frozen dev calibration artifact: selected_threshold=%s", frozen_thr)

    await init_db_pool()
    try:
        async with get_db_connection() as conn:
            report = await evaluator.evaluate(
                dataset=dataset,
                conn=conn,
                provider=provider,
                quota_manager=qm,
                split_filter=None if split == "all" else split,
                frozen_dev_threshold=frozen_thr,
                has_frozen_dev_threshold=has_frozen_thr,
            )
    finally:
        await close_db_pool()

    if split == "dev":
        out_path = report_path or Path("data/reports/retrieval_evaluation_dev_live_report.json")
    elif split == "held_out":
        out_path = report_path or Path("data/reports/retrieval_evaluation_held_out_live_report.json")
    else:
        out_path = report_path or Path("data/reports/retrieval_evaluation_live_report.json")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if split == "dev" and not report.incomplete_evaluation and report.dev_metrics_at_5 is not None:
        artifact = FrozenCalibrationArtifact(
            benchmark_version=report.benchmark_version,
            benchmark_fingerprint=bench_fp,
            review_status=report.review_status,
            requires_human_review=True,
            selected_threshold=report.selected_dev_threshold,
            selection_objective=(
                "Minimize incorrect abstentions, then maximize (F1@5 + nDCG@5) on dev split; "
                "tie-breaker favors None or lower threshold."
            ),
            frozen_at_utc=datetime.now(timezone.utc).isoformat(),
            dev_query_count=report.split_counts["dev"],
            dev_metrics_at_5=report.dev_metrics_at_5,
            threshold_sweep_dev=report.threshold_sweep_dev,
        )
        cal_path.write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
        logger.info("FROZE DEV CALIBRATION ARTIFACT: threshold=%s -> %s", artifact.selected_threshold, cal_path)

    if split == "held_out":
        dev_rep_path = Path("data/reports/retrieval_evaluation_dev_live_report.json")
        if dev_rep_path.exists():
            dev_rep = RetrievalEvaluationReport.model_validate_json(dev_rep_path.read_text(encoding="utf-8"))
            combined_path = Path("data/reports/retrieval_evaluation_live_report.json")
            combined_summary = {
                "execution_mode": "live",
                "benchmark_version": report.benchmark_version,
                "benchmark_fingerprint": bench_fp,
                "review_status": report.review_status,
                "note": report.note,
                "dev_external_api_requests": dev_rep.external_api_requests,
                "held_out_external_api_requests": report.external_api_requests,
                "total_external_api_requests": dev_rep.external_api_requests + report.external_api_requests,
                "selected_dev_threshold": frozen_thr,
                "dev_metrics_at_5": dev_rep.dev_metrics_at_5.model_dump(mode="json") if dev_rep.dev_metrics_at_5 else None,
                "held_out_baseline_at_5": report.held_out_metrics_at_5.model_dump(mode="json") if report.held_out_metrics_at_5 else None,
                "held_out_at_selected_threshold": report.held_out_at_selected_threshold.model_dump(mode="json") if report.held_out_at_selected_threshold else None,
                "dev_latency_summary": dev_rep.latency_summary,
                "held_out_latency_summary": report.latency_summary,
                "dev_quota_wait_duration_ms": dev_rep.quota_wait_duration_ms,
                "held_out_quota_wait_duration_ms": report.quota_wait_duration_ms,
            }
            combined_path.write_text(json.dumps(combined_summary, indent=2) + "\n", encoding="utf-8")
            logger.info("WROTE COMBINED LIVE SUMMARY -> %s", combined_path)

    logger.info(
        "LIVE EVALUATION COMPLETE (split=%s): queries=%d | incomplete=%s | api_calls=%d -> %s",
        split,
        report.split_counts["total"],
        report.incomplete_evaluation,
        report.external_api_requests,
        out_path,
    )
    return 1 if report.incomplete_evaluation else 0


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    parser = argparse.ArgumentParser(description="InterviewForge AI RAG retrieval evaluation CLI.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline", action="store_true", help="Run offline mocked evaluation (default).")
    group.add_argument("--live", action="store_true", help="Run controlled live evaluation (requires authorization).")
    parser.add_argument("--split", choices=["all", "dev", "held_out"], default="all")
    parser.add_argument("--top-k", type=str, default="1,3,5,10", help="Comma-separated K values.")
    parser.add_argument("--max-requests", type=int, default=30, help="Max external Gemini API requests in --live mode.")
    parser.add_argument("--report-path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    k_vals = sorted({int(x.strip()) for x in args.top_k.split(",") if x.strip()})
    if args.live:
        out = Path(args.report_path) if args.report_path else None
        return asyncio.run(run_live(args.split, k_vals, args.max_requests, out, args.seed))

    out = Path(args.report_path) if args.report_path else Path("data/reports/retrieval_evaluation_report.json")
    return asyncio.run(run_offline(args.split, k_vals, out, args.seed))


if __name__ == "__main__":
    sys.exit(main())
