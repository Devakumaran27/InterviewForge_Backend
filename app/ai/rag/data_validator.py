import re
from collections import Counter
from typing import Any

from pydantic import ValidationError

from app.schemas.evaluation import EvaluationTestRecord
from app.schemas.job_description import JobDescriptionRecord
from app.schemas.question import QuestionRecord
from app.schemas.resource import LearningResourceRecord
from app.schemas.rubric import RubricRecord


_PROMPT_LEAD_PREFIXES = (
    "explain", "describe", "compare", "implement", "discuss", "write", "design",
    "outline", "contrast", "walk through", "analyze", "identify", "list", "define",
    "show", "give", "propose", "trace", "evaluate", "refactor", "debug", "name ",
    "how", "what", "why", "when", "where", "which", "can ", "could ", "would ",
    "should ", "given ", "suppose ", "consider ",
)


def validate_question_quality(
    question_text: Any, *, reference_answer: str = ""
) -> tuple[bool, str | None]:
    """Validate that a prompt is an actionable interview question without answer leakage."""
    if not isinstance(question_text, str):
        return False, "empty_or_malformed_question"
    cleaned = question_text.strip()
    q_norm = " ".join(cleaned.lower().split())
    if len(q_norm) < 12:
        return False, "empty_or_malformed_question"
    ref_stripped = reference_answer.strip()
    if ref_stripped.startswith('{"value":'):
        return False, "answer_leakage_true_false_marker"
    ref_norm = " ".join(ref_stripped.lower().split())
    if len(ref_norm) >= 24 and ref_norm in q_norm:
        return False, "answer_leakage_reference_in_question"
    if re.search(r"\b(what does this print|which line (is wrong|breaks))\b", q_norm) and "```" not in cleaned:
        return False, "incomplete_missing_code_snippet"
    if "?" in cleaned:
        return True, None
    lead = re.sub(r"^\[[^\]]+\]\s*", "", q_norm)
    clauses = [lead, *(part.strip() for part in lead.split(", ")[1:3])]
    if any(c.startswith(_PROMPT_LEAD_PREFIXES) for c in clauses):
        return True, None
    if cleaned.endswith("."):
        return False, "declarative_statement_not_question"
    return True, None


class DataValidator:
    """Validates schemas, uniqueness, referential integrity, and distributions."""

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def validate_all(
        self,
        questions: list[dict[str, Any]],
        rubrics: list[dict[str, Any]] | None = None,
        job_descriptions: list[dict[str, Any]] | None = None,
        evaluation_tests: list[dict[str, Any]] | None = None,
        learning_resources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Execute full dataset validation and return a structured report."""
        self.errors.clear()
        self.warnings.clear()

        rubrics = rubrics or []
        job_descriptions = job_descriptions or []
        evaluation_tests = evaluation_tests or []
        learning_resources = learning_resources or []

        valid_questions, invalid_q = self._validate_questions(questions)
        valid_rubrics, invalid_r = self._validate_rubrics(rubrics, valid_questions)
        valid_jds, invalid_j = self._validate_job_descriptions(job_descriptions)
        valid_tests, invalid_t = self._validate_evaluation_tests(evaluation_tests, valid_questions)
        valid_res, invalid_res = self._validate_learning_resources(learning_resources)

        duplicate_count = self._check_duplicate_questions(questions)

        total_records = (
            len(questions)
            + len(rubrics)
            + len(job_descriptions)
            + len(evaluation_tests)
            + len(learning_resources)
        )
        invalid_records = invalid_q + invalid_r + invalid_j + invalid_t + invalid_res
        valid_records = (
            len(valid_questions)
            + len(valid_rubrics)
            + len(valid_jds)
            + len(valid_tests)
            + len(valid_res)
        )

        domain_dist = dict(Counter(q["domain"] for q in valid_questions.values()))
        difficulty_dist = dict(Counter(q["difficulty"] for q in valid_questions.values()))
        source_dist = dict(Counter(q["source"]["source_name"] for q in valid_questions.values()))

        return {
            "is_valid": len(self.errors) == 0,
            "total_records": total_records,
            "valid_records": valid_records,
            "invalid_records": invalid_records,
            "duplicate_records": duplicate_count,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "domain_distribution": domain_dist,
            "difficulty_distribution": difficulty_dist,
            "source_distribution": source_dist,
        }

    def _validate_questions(
        self, questions: list[dict[str, Any]]
    ) -> tuple[dict[str, dict[str, Any]], int]:
        valid: dict[str, dict[str, Any]] = {}
        invalid_count = 0
        seen_ids: set[str] = set()

        for idx, item in enumerate(questions):
            try:
                model = QuestionRecord.model_validate(item)
            except ValidationError as exc:
                invalid_count += 1
                self.errors.append(f"Question[{idx}] schema error: {exc.errors()[0]['msg']}")
                continue

            if model.question_id in seen_ids:
                invalid_count += 1
                self.errors.append(f"Duplicate question_id: {model.question_id}")
                continue
            seen_ids.add(model.question_id)

            q_ok, q_reason = validate_question_quality(
                model.question_text, reference_answer=model.reference_answer
            )
            if not q_ok:
                invalid_count += 1
                self.errors.append(f"Question '{model.question_id}' quality error: {q_reason}")
                continue

            if not model.expected_concepts:
                self.warnings.append(
                    f"Question '{model.question_id}' has empty expected_concepts."
                )

            valid[model.question_id] = model.model_dump(mode="json")

        return valid, invalid_count

    def _check_duplicate_questions(self, questions: list[dict[str, Any]]) -> int:
        seen_hashes: set[str] = set()
        dups = 0
        for item in questions:
            chash = item.get("source", {}).get("content_hash")
            if chash:
                if chash in seen_hashes:
                    dups += 1
                    self.errors.append(f"Duplicate question content_hash detected: {chash}")
                seen_hashes.add(chash)
        return dups

    def _validate_rubrics(
        self, rubrics: list[dict[str, Any]], valid_questions: dict[str, dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int]:
        valid: list[dict[str, Any]] = []
        invalid_count = 0
        seen_ids: set[str] = set()
        covered_qids: set[str] = set()

        for idx, item in enumerate(rubrics):
            try:
                model = RubricRecord.model_validate(item)
            except ValidationError as exc:
                invalid_count += 1
                self.errors.append(f"Rubric[{idx}] schema error: {exc.errors()[0]['msg']}")
                continue

            if model.rubric_id in seen_ids:
                invalid_count += 1
                self.errors.append(f"Duplicate rubric_id: {model.rubric_id}")
                continue
            seen_ids.add(model.rubric_id)

            if model.question_id not in valid_questions:
                invalid_count += 1
                self.errors.append(
                    f"Rubric '{model.rubric_id}' references missing question_id '{model.question_id}'."
                )
                continue

            covered_qids.add(model.question_id)
            valid.append(model.model_dump(mode="json"))

        if rubrics:
            for qid in valid_questions:
                if qid not in covered_qids:
                    self.warnings.append(f"Question '{qid}' has no linked rubric.")

        return valid, invalid_count

    def _validate_job_descriptions(
        self, job_descriptions: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int]:
        valid: list[dict[str, Any]] = []
        invalid_count = 0
        seen_ids: set[str] = set()

        for idx, item in enumerate(job_descriptions):
            try:
                model = JobDescriptionRecord.model_validate(item)
            except ValidationError as exc:
                invalid_count += 1
                self.errors.append(f"JobDescription[{idx}] schema error: {exc.errors()[0]['msg']}")
                continue

            if model.job_id in seen_ids:
                invalid_count += 1
                self.errors.append(f"Duplicate job_id: {model.job_id}")
                continue
            seen_ids.add(model.job_id)
            valid.append(model.model_dump(mode="json"))

        return valid, invalid_count

    def _validate_evaluation_tests(
        self, tests: list[dict[str, Any]], valid_questions: dict[str, dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int]:
        valid: list[dict[str, Any]] = []
        invalid_count = 0
        seen_ids: set[str] = set()

        for idx, item in enumerate(tests):
            try:
                model = EvaluationTestRecord.model_validate(item)
            except ValidationError as exc:
                invalid_count += 1
                self.errors.append(f"EvaluationTest[{idx}] schema error: {exc.errors()[0]['msg']}")
                continue

            if model.test_id in seen_ids:
                invalid_count += 1
                self.errors.append(f"Duplicate test_id: {model.test_id}")
                continue
            seen_ids.add(model.test_id)

            if model.question_id not in valid_questions:
                invalid_count += 1
                self.errors.append(
                    f"EvaluationTest '{model.test_id}' references missing question_id '{model.question_id}'."
                )
                continue

            valid.append(model.model_dump(mode="json"))

        return valid, invalid_count

    def _validate_learning_resources(
        self, resources: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int]:
        valid: list[dict[str, Any]] = []
        invalid_count = 0
        seen_ids: set[str] = set()

        for idx, item in enumerate(resources):
            try:
                model = LearningResourceRecord.model_validate(item)
            except ValidationError as exc:
                invalid_count += 1
                self.errors.append(f"LearningResource[{idx}] schema error: {exc.errors()[0]['msg']}")
                continue

            if model.resource_id in seen_ids:
                invalid_count += 1
                self.errors.append(f"Duplicate resource_id: {model.resource_id}")
                continue
            seen_ids.add(model.resource_id)
            valid.append(model.model_dump(mode="json"))

        return valid, invalid_count
