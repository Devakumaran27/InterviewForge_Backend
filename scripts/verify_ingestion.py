import asyncio
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.rag_ingestion import RAGIngestionPipeline
from app.database.connection import close_db_pool, get_db_connection, init_db_pool


async def main_async() -> int:
    pipeline = RAGIngestionPipeline()
    bundle = pipeline.load_and_validate_inputs()
    expected_q_ids = {q["question_id"] for q in bundle["questions"]}
    expected_r_ids = {r["resource_id"] for r in bundle["learning_resources"]}

    await init_db_pool()
    try:
        async with get_db_connection() as conn:
            report = await RAGIngestionPipeline.verify_database_integrity(
                conn,
                expected_question_ids=expected_q_ids,
                expected_resource_ids=expected_r_ids,
            )
    finally:
        await close_db_pool()

    report_path = Path("data/reports/ingestion_verification_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.is_valid else 1


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
