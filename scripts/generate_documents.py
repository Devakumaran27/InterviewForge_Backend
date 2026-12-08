import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.document_generator import DocumentGenerator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    """Generate and validate structured RAG documents from curated datasets."""
    try:
        generator = DocumentGenerator("data/processed")
        report = generator.generate_and_save(
            documents_dir="data/documents",
            reports_dir="data/reports",
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Document generation failed: %s", exc)
        return 1

    logger.info(
        "Generated %d question docs + %d resource docs (%d total) | is_valid=%s | errors=%d",
        report["question_documents_count"],
        report["resource_documents_count"],
        report["total_documents_count"],
        report["is_valid"],
        report["error_count"],
    )

    if not report["is_valid"]:
        for err in report["errors"]:
            logger.error("Validation error: %s", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
