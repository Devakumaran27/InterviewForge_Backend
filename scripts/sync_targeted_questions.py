"""Phase 15.5.5 — CLI entrypoint for targeted 15-question DB & RAG synchronization."""

from __future__ import annotations

import argparse
import asyncio
import json
import selectors
import sys
from pathlib import Path

import psycopg

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api.runtime import _BoundedEmbeddingProvider, _PersistentAcceptanceBudget
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.config import get_settings
from app.services.targeted_rag_sync import build_targeted_sync_artifacts, sync_targeted_questions


async def _run(execute: bool) -> int:
    settings = get_settings()
    artifacts = build_targeted_sync_artifacts()
    provider = None
    if execute:
        store = _PersistentAcceptanceBudget(Path(settings.llm_usage_ledger_path) / "live_acceptance_budget.json")
        raw_provider = GeminiEmbeddingService(settings=settings)
        provider = _BoundedEmbeddingProvider(
            raw_provider, max_requests=settings.embedding_live_max_requests, store=store
        )
    async with await psycopg.AsyncConnection.connect(settings.database_url.get_secret_value()) as conn:
        report = await sync_targeted_questions(
            conn,
            provider=provider,
            artifacts=artifacts,
            dry_run=not execute,
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dimensions,
            documents_path=Path("data/documents/question_documents.json") if execute else None,
            chunks_path=Path("data/chunks/question_chunks.json") if execute else None,
        )
    print(json.dumps(report.__dict__, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Targeted 15-question RAG synchronization.")
    parser.add_argument("--execute", action="store_true", help="Execute live embedding + DB transaction.")
    args = parser.parse_args()
    loop_factory = lambda: asyncio.SelectorEventLoop(selectors.SelectSelector())
    return asyncio.run(_run(args.execute), loop_factory=loop_factory)


if __name__ == "__main__":
    raise SystemExit(main())
