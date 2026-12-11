"""Phase 9 Read-only verification of persistent interview memory & checkpoint tables."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.database.connection import close_db_pool, get_db_connection, init_db_pool
from app.database.schema_validator import DatabaseSchemaValidator

INTERVIEW_TABLES = (
    "interviews",
    "interview_turns",
    "competency_scores",
    "assessment_reports",
    "interview_submissions",
)
CHECKPOINT_TABLES = (
    "checkpoint_migrations",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
)


async def verify_schema_async() -> dict[str, Any]:
    """Inspect existing KB tables, Phase 9 interview tables, checkpoint tables, and RLS."""
    await init_db_pool()
    try:
        async with get_db_connection() as conn:
            base = await DatabaseSchemaValidator().validate(conn)
            tables_found = set(base.get("tables_found", []))
            rls_tables = set(base.get("rls_enabled_tables", []))
            missing_interview = [t for t in INTERVIEW_TABLES if t not in tables_found]
            missing_ckpt = [t for t in CHECKPOINT_TABLES if t not in tables_found]
            missing_rls = [t for t in (*INTERVIEW_TABLES, *CHECKPOINT_TABLES) if t in tables_found and t not in rls_tables]
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM interviewforge.job_descriptions) AS jds,
                        (SELECT COUNT(*) FROM interviewforge.question_bank) AS questions,
                        (SELECT COUNT(*) FROM interviewforge.evaluation_rubrics) AS rubrics,
                        (SELECT COUNT(*) FROM interviewforge.learning_resources) AS resources,
                        (SELECT COUNT(*) FROM interviewforge.rag_documents) AS docs,
                        (SELECT COUNT(*) FROM interviewforge.rag_chunks) AS chunks,
                        (SELECT COUNT(*) FROM interviewforge.rag_embeddings) AS embeddings;
                    """
                )
                counts_row = await cur.fetchone()
    finally:
        await close_db_pool()

    kb_counts = {
        "job_descriptions": int(counts_row[0]),
        "question_bank": int(counts_row[1]),
        "evaluation_rubrics": int(counts_row[2]),
        "learning_resources": int(counts_row[3]),
        "rag_documents": int(counts_row[4]),
        "rag_chunks": int(counts_row[5]),
        "rag_embeddings": int(counts_row[6]),
    }
    is_valid = bool(base["is_valid"]) and not missing_interview and not missing_ckpt and not missing_rls
    return {
        "is_valid": is_valid,
        "applied_migrations": base.get("applied_migrations", []),
        "missing_interview_tables": missing_interview,
        "missing_checkpoint_tables": missing_ckpt,
        "missing_rls_tables": missing_rls,
        "knowledge_base_counts": kb_counts,
        "total_knowledge_records": sum(kb_counts.values()),
    }


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    report = asyncio.run(verify_schema_async())
    print(json.dumps(report, indent=2))
    return 0 if report["is_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
