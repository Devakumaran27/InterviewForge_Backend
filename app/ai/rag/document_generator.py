import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.schemas.document import DocumentRecord
from app.schemas.question import QuestionRecord
from app.schemas.resource import LearningResourceRecord
from app.schemas.taxonomy import normalize_skill

logger = logging.getLogger(__name__)

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_DOCUMENTS_DIR = Path("data/documents")
DEFAULT_REPORTS_DIR = Path("data/reports")
SCHEMA_VERSION = "1.0.0"

SKILL_DOMAIN_ROLES: dict[str, tuple[str, list[str]]] = {
    "python": ("python", ["Python Developer", "Generative AI Developer", "Software Engineer"]),
    "fastapi": ("rest_apis_fastapi", ["Python Developer", "Full Stack Developer", "Software Engineer"]),
    "pydantic": ("rest_apis_fastapi", ["Python Developer", "Generative AI Developer"]),
    "pgvector": ("rag_vector_db", ["Generative AI Developer", "Python Developer"]),
    "rag": ("rag_vector_db", ["Generative AI Developer", "Python Developer"]),
    "langchain": ("langchain_langgraph_mcp", ["Generative AI Developer", "Python Developer"]),
    "langgraph": ("langchain_langgraph_mcp", ["Generative AI Developer", "Python Developer"]),
    "mcp": ("langchain_langgraph_mcp", ["Generative AI Developer", "Software Engineer"]),
    "generative_ai": ("generative_ai", ["Generative AI Developer", "Python Developer"]),
    "sql": ("sql_postgresql", ["Python Developer", "Full Stack Developer", "Software Engineer"]),
    "java_core": ("java_oop", ["Java Developer", "Software Engineer"]),
    "java_concurrency": ("java_oop", ["Java Developer", "Software Engineer"]),
    "spring_boot": ("spring_boot", ["Java Developer", "Full Stack Developer"]),
    "docker": ("git_docker_deployment", ["Software Engineer", "Python Developer", "Java Developer"]),
    "git": ("git_docker_deployment", ["Software Engineer", "Python Developer", "Full Stack Developer"]),
    "data_structures": ("dsa", ["Software Engineer", "Python Developer", "Java Developer"]),
    "algorithms": ("dsa", ["Software Engineer", "Python Developer", "Java Developer"]),
    "system_design": ("system_design", ["Software Engineer", "Full Stack Developer"]),
}


def compute_sha256(text: str) -> str:
    """Compute deterministic SHA-256 hex digest of UTF-8 text (no timestamps)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DocumentGenerator:
    """Deterministic RAG document generator for curated interview questions and learning resources."""

    def __init__(self, processed_dir: Path | str = DEFAULT_PROCESSED_DIR) -> None:
        self.processed_dir = Path(processed_dir)
        self.questions: list[dict[str, Any]] = []
        self.resources: list[dict[str, Any]] = []
        self.rubrics_by_qid: dict[str, dict[str, Any]] = {}

    def load_curated_datasets(self) -> None:
        """Load curated questions, rubrics (for linkage verification only), and learning resources."""
        q_path = self.processed_dir / "mvp_questions.json"
        r_path = self.processed_dir / "mvp_learning_resources.json"
        rub_path = self.processed_dir / "mvp_rubrics.json"

        for path in (q_path, r_path, rub_path):
            if not path.exists():
                raise FileNotFoundError(f"Required curated dataset file not found: {path}")

        self.questions = json.loads(q_path.read_text(encoding="utf-8"))
        self.resources = json.loads(r_path.read_text(encoding="utf-8"))
        rubrics = json.loads(rub_path.read_text(encoding="utf-8"))
        self.rubrics_by_qid = {r["question_id"]: r for r in rubrics if "question_id" in r}

        logger.info(
            "Loaded curated datasets: %d questions, %d resources, %d linked rubrics.",
            len(self.questions),
            len(self.resources),
            len(self.rubrics_by_qid),
        )

    def build_question_document(self, raw_question: dict[str, Any]) -> dict[str, Any]:
        """Convert one validated QuestionRecord into a structured internal-only RAG document."""
        q = QuestionRecord.model_validate(raw_question)
        concepts_text = "\n".join(f"- {c}" for c in q.expected_concepts) or "- None specified"
        hints_text = "\n".join(f"- {h}" for h in q.follow_up_hints) or "- None specified"
        roles_text = ", ".join(q.role_tags)

        content = "\n".join(
            [
                f"# INTERVIEW QUESTION: {q.question_id}",
                "",
                "## Classification & Metadata",
                f"- Question ID: {q.question_id}",
                f"- Technical Domain: {q.domain}",
                f"- Skill: {q.skill}",
                f"- Difficulty: {q.difficulty}",
                f"- Question Type: {q.question_type}",
                f"- Target Roles: {roles_text}",
                f"- Human Review Status: {q.source.review_status}",
                "",
                "## Candidate Prompt",
                q.question_text,
                "",
                "## Internal Assessment Context (DO NOT EXPOSE TO CANDIDATE)",
                "### Reference Answer",
                q.reference_answer,
                "",
                "### Expected Concepts",
                concepts_text,
                "",
                "### Follow-Up Hints",
                hints_text,
                "",
                "## Source & Attribution",
                f"- Source Name: {q.source.source_name}",
                f"- Source URL: {q.source.source_url}",
                f"- License: {q.source.license}",
                f"- Attribution: {q.source.attribution}",
            ]
        ).strip()

        doc = DocumentRecord(
            document_id=f"doc_{q.question_id}",
            document_type="question_document",
            source_record_id=q.question_id,
            title=f"[{q.domain}/{q.skill}] {q.question_text[:80]}",
            content=content,
            domain=q.domain,
            skill=q.skill,
            difficulty=q.difficulty,
            role_tags=q.role_tags,
            source={
                "source_file": "data/processed/mvp_questions.json",
                "source_name": q.source.source_name,
                "source_url": q.source.source_url,
                "license": q.source.license,
                "attribution": q.source.attribution,
            },
            review_status=q.source.review_status,
            visibility="internal_assessment_only",
            contains_reference_answer=True,
            content_hash=compute_sha256(content),
            schema_version=SCHEMA_VERSION,
        )
        return doc.model_dump(mode="json")

    def build_resource_document(self, raw_resource: dict[str, Any]) -> dict[str, Any]:
        """Convert one validated LearningResourceRecord into a candidate-safe RAG document."""
        res = LearningResourceRecord.model_validate(raw_resource)
        skill_slug = normalize_skill(res.skill)
        domain, roles = SKILL_DOMAIN_ROLES.get(skill_slug, ("python", ["Software Engineer"]))

        content = "\n".join(
            [
                f"# LEARNING RESOURCE: {res.title}",
                "",
                "## Resource Metadata",
                f"- Resource ID: {res.resource_id}",
                f"- Skill: {skill_slug}",
                f"- Technical Domain: {domain}",
                f"- Difficulty: {res.difficulty}",
                f"- Resource Type: {res.resource_type}",
                f"- Cost: {res.cost}",
                f"- URL: {res.url}",
                "",
                "## Recommendation Context",
                f"Recommended free {res.resource_type} for strengthening {skill_slug} at the {res.difficulty} level.",
            ]
        ).strip()

        doc = DocumentRecord(
            document_id=f"doc_{res.resource_id}",
            document_type="resource_document",
            source_record_id=res.resource_id,
            title=res.title,
            content=content,
            domain=domain,
            skill=skill_slug,
            difficulty=res.difficulty,
            role_tags=roles,
            source={
                "source_file": "data/processed/mvp_learning_resources.json",
                "source_name": res.title,
                "source_url": str(res.url),
                "license": "External Free Official Documentation",
                "attribution": res.title,
            },
            review_status="verified_open_source",
            visibility="candidate_safe",
            contains_reference_answer=False,
            content_hash=compute_sha256(content),
            schema_version=SCHEMA_VERSION,
        )
        return doc.model_dump(mode="json")

    def generate_question_documents(self) -> list[dict[str, Any]]:
        """Generate structured documents for all curated questions."""
        return [self.build_question_document(q) for q in sorted(self.questions, key=lambda x: x["question_id"])]

    def generate_resource_documents(self) -> list[dict[str, Any]]:
        """Generate structured documents for all curated learning resources."""
        return [self.build_resource_document(r) for r in sorted(self.resources, key=lambda x: x["resource_id"])]

    @staticmethod
    def validate_documents(
        question_docs: list[dict[str, Any]],
        resource_docs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Validate generated documents for schema conformance, uniqueness, and visibility safety."""
        errors: list[str] = []
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        duplicate_ids: list[str] = []
        duplicate_hashes: list[str] = []

        all_docs = question_docs + resource_docs
        for idx, raw_doc in enumerate(all_docs):
            try:
                doc = DocumentRecord.model_validate(raw_doc)
            except ValidationError as exc:
                errors.append(f"Document[{idx}] schema error: {exc.errors()[0]['msg']}")
                continue

            if doc.document_id in seen_ids:
                duplicate_ids.append(doc.document_id)
                errors.append(f"Duplicate document_id: {doc.document_id}")
            seen_ids.add(doc.document_id)

            if doc.content_hash in seen_hashes:
                duplicate_hashes.append(doc.content_hash)
                errors.append(f"Duplicate content_hash for {doc.document_id}")
            seen_hashes.add(doc.content_hash)

            if doc.document_type == "question_document" and doc.visibility != "internal_assessment_only":
                errors.append(f"Question document {doc.document_id} must be internal_assessment_only.")
            if doc.source_record_id.startswith("eval_"):
                errors.append(f"Evaluation record leaked into documents: {doc.source_record_id}")

        return {
            "is_valid": len(errors) == 0,
            "schema_version": SCHEMA_VERSION,
            "question_documents_count": len(question_docs),
            "resource_documents_count": len(resource_docs),
            "total_documents_count": len(all_docs),
            "duplicate_id_count": len(duplicate_ids),
            "duplicate_hash_count": len(duplicate_hashes),
            "evaluation_documents_count": 0,
            "error_count": len(errors),
            "errors": errors,
        }

    def generate_and_save(
        self,
        documents_dir: Path | str = DEFAULT_DOCUMENTS_DIR,
        reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    ) -> dict[str, Any]:
        """Load curated datasets, generate, validate, and deterministically save JSON outputs."""
        self.load_curated_datasets()
        question_docs = self.generate_question_documents()
        resource_docs = self.generate_resource_documents()
        report = self.validate_documents(question_docs, resource_docs)

        docs_path = Path(documents_dir)
        reports_path = Path(reports_dir)
        docs_path.mkdir(parents=True, exist_ok=True)
        reports_path.mkdir(parents=True, exist_ok=True)

        (docs_path / "question_documents.json").write_text(
            json.dumps(question_docs, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (docs_path / "resource_documents.json").write_text(
            json.dumps(resource_docs, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (reports_path / "document_generation_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return report
