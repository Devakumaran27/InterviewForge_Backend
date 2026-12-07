import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.data_validator import DataValidator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_json(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset file missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    """Validate processed MVP datasets and evaluation test cases."""
    processed_dir = Path("data/processed")
    evaluation_dir = Path("evaluation")

    try:
        questions = _load_json(processed_dir / "mvp_questions.json")
        rubrics = _load_json(processed_dir / "mvp_rubrics.json")
        jds = _load_json(processed_dir / "mvp_job_descriptions.json")
        resources = _load_json(processed_dir / "mvp_learning_resources.json")
        eval_tests = _load_json(evaluation_dir / "mvp_evaluation_tests.json")
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        logger.error("Failed to load processed dataset files: %s", exc)
        return 1

    validator = DataValidator()
    report = validator.validate_all(
        questions=questions,
        rubrics=rubrics,
        job_descriptions=jds,
        evaluation_tests=eval_tests,
        learning_resources=resources,
    )

    report_path = processed_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    logger.info("Validation is_valid=%s | total=%d | valid=%d | invalid=%d | errors=%d | warnings=%d",
                report["is_valid"], report["total_records"], report["valid_records"],
                report["invalid_records"], report["error_count"], report["warning_count"])

    if not report["is_valid"]:
        for err in report["errors"]:
            logger.error("Validation error: %s", err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
