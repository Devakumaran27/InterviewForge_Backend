import argparse
import asyncio
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.config import Settings


class _OfflineMockModels:
    async def embed_content(self, model: str, contents: str, config: object) -> SimpleNamespace:
        text_lower = contents.lower()
        vec = [0.001] * 768
        if "pgvector" in text_lower or "hnsw" in text_lower or "vector" in text_lower:
            vec[0] = 0.9
            vec[1] = 0.4
        else:
            vec[2] = 0.9
            vec[3] = 0.4
        return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])


class _OfflineMockClient:
    def __init__(self) -> None:
        self.aio = SimpleNamespace(models=_OfflineMockModels())


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


async def run_smoke_test(live: bool) -> int:
    """Run controlled embedding smoke test (offline mocked by default; --live requires explicit opt-in)."""
    if live:
        service = GeminiEmbeddingService()
        mode = "LIVE_GEMINI_API"
    else:
        mock_settings = Settings(database_url="postgresql://user:pass@localhost:5432/db")
        service = GeminiEmbeddingService(settings=mock_settings, client=_OfflineMockClient())
        mode = "OFFLINE_MOCKED"

    doc_primary = "How does pgvector HNSW indexing support fast cosine similarity search in PostgreSQL?"
    doc_related = "Compare pgvector HNSW and IVFFlat approximate nearest neighbor indexes."
    doc_unrelated = "Explain CSS flexbox alignment and grid template columns in web browsers."
    query = "PostgreSQL vector similarity indexing with HNSW"

    t0 = time.perf_counter()
    emb_primary = await service.embed_document(doc_primary)
    emb_related = await service.embed_document(doc_related)
    emb_unrelated = await service.embed_document(doc_unrelated)
    emb_query = await service.embed_query(query)
    total_latency_ms = (time.perf_counter() - t0) * 1000.0

    norms = {}
    est_tokens = 0
    for label, resp in (
        ("doc_primary", emb_primary),
        ("doc_related", emb_related),
        ("doc_unrelated", emb_unrelated),
        ("query", emb_query),
    ):
        norm = math.sqrt(sum(v * v for v in resp.embedding))
        norms[label] = round(norm, 6)
        est_tokens += resp.token_count
        assert resp.embedding_dimensions == 768
        assert len(resp.embedding) == 768
        assert all(math.isfinite(v) for v in resp.embedding)
        assert abs(norm - 1.0) < 1e-5, f"{label} vector not L2-normalized: norm={norm}"

    sim_primary = _cosine_similarity(emb_query.embedding, emb_primary.embedding)
    sim_related = _cosine_similarity(emb_query.embedding, emb_related.embedding)
    sim_unrelated = _cosine_similarity(emb_query.embedding, emb_unrelated.embedding)

    print(f"Mode: {mode}")
    print(f"Model: {emb_query.embedding_model} | Dimensions: {emb_query.embedding_dimensions}")
    print(f"API Request Count: 4 | Total Latency: {total_latency_ms:.1f} ms")
    print(f"Estimated Input Tokens (heuristic): {est_tokens} | Provider-Reported Tokens: N/A (not returned in embed_content response)")
    print(f"Task Types: docs={emb_primary.task_type}, query={emb_query.task_type}")
    print(f"L2 Norms: {norms}")
    print(f"Query vs Primary Doc cosine similarity: {sim_primary:.4f}")
    print(f"Query vs Related Doc cosine similarity: {sim_related:.4f}")
    print(f"Query vs Unrelated Doc cosine similarity: {sim_unrelated:.4f}")
    assert sim_related > sim_unrelated, "Expected related doc similarity > unrelated doc similarity"
    print("Smoke test PASSED.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled embedding smoke test.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute live Gemini API calls (requires GEMINI_API_KEY in .env).",
    )
    args = parser.parse_args()
    return asyncio.run(run_smoke_test(live=args.live))


if __name__ == "__main__":
    sys.exit(main())
