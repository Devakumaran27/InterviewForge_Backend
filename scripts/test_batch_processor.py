import argparse
import asyncio
import hashlib
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.chunking import compute_sha256
from app.ai.rag.embeddings.batch_processor import BatchProcessor
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.token_counter import TokenCounter
from app.config import Settings
from app.schemas.batch import BatchConfiguration

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class _OfflineMockBatchModels:
    async def embed_content(self, model: str, contents: list[str] | str, config: object) -> SimpleNamespace:
        await asyncio.sleep(0.01)
        texts = [contents] if isinstance(contents, str) else list(contents)
        embeddings = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [((digest[i % len(digest)] / 255.0) + 0.01) for i in range(768)]
            embeddings.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=embeddings)


class _OfflineMockBatchClient:
    def __init__(self) -> None:
        self.aio = SimpleNamespace(models=_OfflineMockBatchModels())


def _build_synthetic_live_chunks() -> list[dict]:
    """Create 8 synthetic chunks for controlled opt-in live batch testing."""
    tc = TokenCounter()
    samples = [
        ("q_syn_01", "python", "python", "easy", "What is a Python generator and how does yield work?"),
        ("q_syn_02", "rest_apis_fastapi", "fastapi", "easy", "Why use FastAPI lifespan instead of on_event?"),
        ("q_syn_03", "rag_vector_db", "pgvector", "medium", "How does pgvector HNSW index cosine similarity?"),
        ("q_syn_04", "langchain_langgraph_mcp", "langgraph", "medium", "How do LangGraph conditional edges route state?"),
        ("q_syn_05", "sql_postgresql", "sql", "medium", "When should you use a composite B-tree index in PostgreSQL?"),
        ("q_syn_06", "java_oop", "java_core", "easy", "When should you choose a Java interface over an abstract class?"),
        ("q_syn_07", "spring_boot", "spring_boot", "medium", "Why is constructor injection preferred in Spring Boot?"),
        ("q_syn_08", "git_docker_deployment", "docker", "medium", "What are the benefits of multi-stage Docker builds?"),
    ]
    chunks: list[dict] = []
    for idx, (qid, domain, skill, diff, prompt) in enumerate(samples):
        emb_text = f"Domain: {domain} | Skill: {skill} | Difficulty: {diff}\nQuestion: {prompt}"
        chash = compute_sha256(emb_text)
        chunks.append(
            {
                "chunk_id": f"doc_{qid}_c000",
                "document_id": f"doc_{qid}",
                "source_record_id": qid,
                "document_type": "question_document",
                "chunk_index": 0,
                "total_chunks": 1,
                "content": emb_text,
                "embedding_text": emb_text,
                "token_count": max(1, tc.count_tokens(emb_text)),
                "token_count_method": tc.method_name,
                "char_start": 0,
                "char_end": len(emb_text),
                "injected_context_prefix": "",
                "domain": domain,
                "skill": skill,
                "difficulty": diff,
                "role_tags": ["Software Engineer"],
                "source": {
                    "source_file": "synthetic_smoke_test",
                    "source_name": "Synthetic Smoke Test",
                    "source_url": "https://example.com",
                    "license": "Original",
                    "attribution": "InterviewForge AI",
                },
                "review_status": "requires_human_review",
                "visibility": "internal_assessment_only",
                "contains_reference_answer": False,
                "content_hash": chash,
                "embedding_text_hash": chash,
                "parent_document_hash": chash,
                "chunking_strategy": "atomic_record",
                "schema_version": "1.0.0",
            }
        )
    return chunks


async def run_batch_smoke_test(live: bool) -> int:
    """Run batch processor smoke test (offline 130 chunks by default; --live uses 8 synthetic inputs)."""
    import math

    if live:
        chunks = _build_synthetic_live_chunks()
        service = GeminiEmbeddingService()
        config = BatchConfiguration(
            batch_size=4,
            max_concurrency=2,
            max_retries=0,
            max_api_requests=2,
        )
        processor = BatchProcessor(provider=service, config=config, execution_mode="live")
        report_path = Path("data/reports/batch_live_verification_report.json")
    else:
        q_path = Path("data/chunks/question_chunks.json")
        r_path = Path("data/chunks/resource_chunks.json")
        if not q_path.exists() or not r_path.exists():
            logger.error("Chunk files missing; run scripts/generate_chunks.py first.")
            return 1
        chunks = json.loads(q_path.read_text(encoding="utf-8")) + json.loads(r_path.read_text(encoding="utf-8"))
        mock_settings = Settings(_env_file=None, database_url="postgresql://user:pass@localhost:5432/db")
        service = GeminiEmbeddingService(settings=mock_settings, client=_OfflineMockBatchClient())
        config = BatchConfiguration(
            batch_size=mock_settings.embedding_batch_size,
            max_concurrency=mock_settings.embedding_max_concurrency,
            max_retries=mock_settings.embedding_max_retries,
            initial_retry_delay=0.01,
            max_retry_delay=0.05,
        )
        processor = BatchProcessor(provider=service, config=config, execution_mode="offline_mocked")
        report_path = Path("data/reports/batch_processing_report.json")

    records, failures, report = await processor.process_chunks(chunks)

    norms = [round(math.sqrt(sum(v * v for v in r.embedding)), 6) for r in records]
    ordering_ok = [r.chunk_id for r in records] == [c["chunk_id"] for c in chunks]

    report_payload = report.model_dump(mode="json")
    if live:
        report_payload["vector_validation"] = {
            "returned_vectors": len(records),
            "dimensions_per_vector": 768,
            "all_finite_and_l2_normalized": all(abs(n - 1.0) < 1e-5 for n in norms),
            "l2_norms": norms,
            "deterministic_chunk_ordering_verified": ordering_ok,
        }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    logger.info(
        "Batch run (%s): chunks=%d, batches=%d, success=%d, failed=%d, actual_api=%d, mock_api=%d, max_conc=%d, eps=%.2f, valid=%s",
        report.execution_mode,
        report.total_input_chunks,
        report.total_planned_batches,
        report.successful_embeddings,
        report.failed_embeddings,
        report.actual_api_request_count,
        report.mock_provider_request_count,
        report.max_observed_concurrency,
        report.embeddings_per_second,
        report.is_valid,
    )
    if live:
        logger.info(
            "Live verification: norms=%s | ordering_ok=%s | batch_latencies_ms=%s",
            norms,
            ordering_ok,
            report.individual_batch_latencies_ms,
        )
    assert len(records) == len(chunks) and len(failures) == 0 and ordering_ok
    return 0 if report.is_valid else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch embedding processor smoke test.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute controlled live batch test (8 synthetic inputs, batch_size=4, concurrency=2).",
    )
    args = parser.parse_args()
    return asyncio.run(run_batch_smoke_test(live=args.live))


if __name__ == "__main__":
    sys.exit(main())
