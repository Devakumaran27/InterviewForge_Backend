import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.data_loader import DataLoader
from app.ai.rag.data_preprocessor import DataPreprocessor
from app.ai.rag.data_validator import DataValidator
from app.ai.rag.mvp_catalog import (
    build_curated_questions,
    build_evaluation_tests,
    build_rubrics_for_questions,
    generate_human_review_report,
    get_job_descriptions,
    get_learning_resources,
)
from app.ai.rag.quality_audit import run_quality_audit

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def write_json(path: Path, payload: object) -> None:
    """Write formatted UTF-8 JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    """Run deterministic dataset preprocessing, quality audit, expansion, and validation."""
    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    evaluation_dir = Path("evaluation")

    loader = DataLoader(raw_dir)
    raw_datasets = loader.load_all_raw()

    open_questions, quarantined, duplicates, prep_stats = DataPreprocessor.preprocess_all(raw_datasets)
    quality_audit = run_quality_audit(open_questions)

    curated_questions = build_curated_questions(open_questions)
    curated_rubrics = build_rubrics_for_questions(curated_questions)
    job_descriptions = get_job_descriptions()
    learning_resources = get_learning_resources()
    evaluation_tests = build_evaluation_tests(curated_questions)

    validator = DataValidator()
    open_report = validator.validate_all(questions=open_questions)
    curated_report = validator.validate_all(
        questions=curated_questions,
        rubrics=curated_rubrics,
        job_descriptions=job_descriptions,
        evaluation_tests=evaluation_tests,
        learning_resources=learning_resources,
    )

    write_json(processed_dir / "open_source_questions.json", open_questions)
    write_json(processed_dir / "quarantined_records.json", quarantined)
    write_json(processed_dir / "duplicate_records.json", duplicates)
    write_json(processed_dir / "preprocessing_stats.json", prep_stats)
    write_json(processed_dir / "quality_audit_report.json", quality_audit)
    write_json(processed_dir / "open_source_validation_report.json", open_report)

    write_json(processed_dir / "mvp_questions.json", curated_questions)
    write_json(processed_dir / "mvp_rubrics.json", curated_rubrics)
    write_json(processed_dir / "mvp_job_descriptions.json", job_descriptions)
    write_json(processed_dir / "mvp_learning_resources.json", learning_resources)
    write_json(processed_dir / "validation_report.json", curated_report)
    write_json(evaluation_dir / "mvp_evaluation_tests.json", evaluation_tests)
    (processed_dir / "human_review_report.md").write_text(
        generate_human_review_report(curated_questions, curated_rubrics, evaluation_tests),
        encoding="utf-8",
    )

    logger.info(
        "Open-source processed: %d questions (%d duplicates, %d quarantined).",
        len(open_questions),
        len(duplicates),
        len(quarantined),
    )
    logger.info(
        "Curated dataset prepared: %d questions, %d rubrics, %d JDs, %d eval tests, %d resources.",
        len(curated_questions),
        len(curated_rubrics),
        len(job_descriptions),
        len(evaluation_tests),
        len(learning_resources),
    )
    logger.info(
        "Curated validation: is_valid=%s, errors=%d, warnings=%d",
        curated_report["is_valid"],
        curated_report["error_count"],
        curated_report["warning_count"],
    )

    if not open_report["is_valid"] or not curated_report["is_valid"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
