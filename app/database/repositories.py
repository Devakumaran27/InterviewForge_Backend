import json
from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import dict_row

from app.schemas.chunk import ChunkRecord
from app.schemas.document import DocumentRecord
from app.schemas.job_description import JobDescriptionRecord
from app.schemas.question import QuestionRecord
from app.schemas.resource import LearningResourceRecord
from app.schemas.rubric import RubricRecord


class CatalogRepository:
    """Parameterized async repository for interview catalog tables."""

    @staticmethod
    async def upsert_job_description(conn: AsyncConnection, raw_jd: dict[str, Any]) -> None:
        jd = JobDescriptionRecord.model_validate(raw_jd)
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.job_descriptions (
                    job_id, job_title, seniority, description, required_skills
                )
                VALUES (%s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (job_id) DO UPDATE SET
                    job_title = EXCLUDED.job_title,
                    seniority = EXCLUDED.seniority,
                    description = EXCLUDED.description,
                    required_skills = EXCLUDED.required_skills,
                    updated_at = NOW();
                """,
                (jd.job_id, jd.job_title, jd.seniority, jd.description, json.dumps(jd.required_skills)),
            )

    @staticmethod
    async def upsert_question(conn: AsyncConnection, raw_q: dict[str, Any]) -> None:
        q = QuestionRecord.model_validate(raw_q)
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.question_bank (
                    question_id, domain, skill, role_tags, difficulty, question_type,
                    question_text, reference_answer, expected_concepts, follow_up_hints,
                    source_metadata, content_hash, review_status, requires_human_review, visibility
                )
                VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s, %s)
                ON CONFLICT (question_id) DO UPDATE SET
                    domain = EXCLUDED.domain,
                    skill = EXCLUDED.skill,
                    role_tags = EXCLUDED.role_tags,
                    difficulty = EXCLUDED.difficulty,
                    question_text = EXCLUDED.question_text,
                    reference_answer = EXCLUDED.reference_answer,
                    expected_concepts = EXCLUDED.expected_concepts,
                    follow_up_hints = EXCLUDED.follow_up_hints,
                    source_metadata = EXCLUDED.source_metadata,
                    content_hash = EXCLUDED.content_hash,
                    review_status = EXCLUDED.review_status,
                    requires_human_review = EXCLUDED.requires_human_review,
                    updated_at = NOW();
                """,
                (
                    q.question_id,
                    q.domain,
                    q.skill,
                    json.dumps(q.role_tags),
                    q.difficulty,
                    q.question_type,
                    q.question_text,
                    q.reference_answer,
                    json.dumps(q.expected_concepts),
                    json.dumps(q.follow_up_hints),
                    q.source.model_dump_json(),
                    q.source.content_hash,
                    q.source.review_status,
                    q.source.requires_human_review,
                    "internal_assessment_only",
                ),
            )

    @staticmethod
    async def upsert_rubric(conn: AsyncConnection, raw_rubric: dict[str, Any]) -> None:
        r = RubricRecord.model_validate(raw_rubric)
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.evaluation_rubrics (
                    rubric_id, question_id, criteria, maximum_score, requires_human_review
                )
                VALUES (%s, %s, %s::jsonb, %s, %s)
                ON CONFLICT (rubric_id) DO UPDATE SET
                    criteria = EXCLUDED.criteria,
                    maximum_score = EXCLUDED.maximum_score,
                    requires_human_review = EXCLUDED.requires_human_review,
                    updated_at = NOW();
                """,
                (
                    r.rubric_id,
                    r.question_id,
                    json.dumps([c.model_dump() for c in r.criteria]),
                    r.maximum_score,
                    r.requires_human_review,
                ),
            )

    @staticmethod
    async def upsert_learning_resource(conn: AsyncConnection, raw_res: dict[str, Any]) -> None:
        res = LearningResourceRecord.model_validate(raw_res)
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.learning_resources (
                    resource_id, skill, difficulty, title, url, resource_type, cost, visibility
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (resource_id) DO UPDATE SET
                    skill = EXCLUDED.skill,
                    difficulty = EXCLUDED.difficulty,
                    title = EXCLUDED.title,
                    url = EXCLUDED.url,
                    resource_type = EXCLUDED.resource_type,
                    updated_at = NOW();
                """,
                (res.resource_id, res.skill, res.difficulty, res.title, str(res.url), res.resource_type, res.cost, "candidate_safe"),
            )

    @staticmethod
    async def list_candidate_safe_resources(
        conn: AsyncConnection,
        skill: str | None = None,
    ) -> list[dict[str, Any]]:
        """Explicit safe projection for candidate-facing learning resource recommendations."""
        async with conn.cursor(row_factory=dict_row) as cur:
            if skill:
                await cur.execute(
                    """
                    SELECT resource_id, skill, difficulty, title, url, resource_type, cost
                    FROM interviewforge.learning_resources
                    WHERE visibility = 'candidate_safe' AND skill = %s
                    ORDER BY resource_id;
                    """,
                    (skill,),
                )
            else:
                await cur.execute(
                    """
                    SELECT resource_id, skill, difficulty, title, url, resource_type, cost
                    FROM interviewforge.learning_resources
                    WHERE visibility = 'candidate_safe'
                    ORDER BY resource_id;
                    """
                )
            return list(await cur.fetchall())

    @staticmethod
    async def get_rubric_by_question(
        conn: AsyncConnection,
        question_id: str,
        rubric_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Read-only lookup of an internal evaluation rubric linked to a question."""
        async with conn.cursor(row_factory=dict_row) as cur:
            if rubric_id:
                await cur.execute(
                    """
                    SELECT rubric_id, question_id, criteria, maximum_score, requires_human_review
                    FROM interviewforge.evaluation_rubrics
                    WHERE question_id = %s AND rubric_id = %s
                    LIMIT 1;
                    """,
                    (question_id, rubric_id),
                )
            else:
                await cur.execute(
                    """
                    SELECT rubric_id, question_id, criteria, maximum_score, requires_human_review
                    FROM interviewforge.evaluation_rubrics
                    WHERE question_id = %s
                    ORDER BY rubric_id
                    LIMIT 1;
                    """,
                    (question_id,),
                )
            row = await cur.fetchone()
            return dict(row) if row is not None else None


class RAGStorageRepository:
    """Parameterized async repository for rag_documents and rag_chunks."""

    @staticmethod
    async def upsert_document(conn: AsyncConnection, raw_doc: dict[str, Any]) -> None:
        doc = DocumentRecord.model_validate(raw_doc)
        question_id = doc.source_record_id if doc.document_type == "question_document" else None
        resource_id = doc.source_record_id if doc.document_type == "resource_document" else None
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.rag_documents (
                    document_id, document_type, source_record_id, question_id, resource_id,
                    title, content, domain, skill, difficulty, role_tags, source_metadata,
                    review_status, visibility, contains_reference_answer, content_hash, schema_version
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id) DO UPDATE SET
                    content = EXCLUDED.content,
                    content_hash = EXCLUDED.content_hash,
                    review_status = EXCLUDED.review_status,
                    visibility = EXCLUDED.visibility,
                    updated_at = NOW();
                """,
                (
                    doc.document_id,
                    doc.document_type,
                    doc.source_record_id,
                    question_id,
                    resource_id,
                    doc.title,
                    doc.content,
                    doc.domain,
                    doc.skill,
                    doc.difficulty,
                    json.dumps(doc.role_tags),
                    doc.source.model_dump_json(),
                    doc.review_status,
                    doc.visibility,
                    doc.contains_reference_answer,
                    doc.content_hash,
                    doc.schema_version,
                ),
            )

    @staticmethod
    async def upsert_chunk(conn: AsyncConnection, raw_chunk: dict[str, Any]) -> None:
        chunk = ChunkRecord.model_validate(raw_chunk)
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.rag_chunks (
                    chunk_id, document_id, source_record_id, document_type, chunk_index, total_chunks,
                    content, embedding_text, token_count, token_count_method, char_start, char_end,
                    injected_context_prefix, domain, skill, difficulty, role_tags, source_metadata,
                    review_status, visibility, contains_reference_answer, content_hash,
                    embedding_text_hash, parent_document_hash, chunking_strategy, schema_version
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s
                )
                ON CONFLICT (chunk_id) DO UPDATE SET
                    content = EXCLUDED.content,
                    embedding_text = EXCLUDED.embedding_text,
                    embedding_text_hash = EXCLUDED.embedding_text_hash,
                    content_hash = EXCLUDED.content_hash,
                    review_status = EXCLUDED.review_status,
                    updated_at = NOW();
                """,
                (
                    chunk.chunk_id,
                    chunk.document_id,
                    chunk.source_record_id,
                    chunk.document_type,
                    chunk.chunk_index,
                    chunk.total_chunks,
                    chunk.content,
                    chunk.embedding_text,
                    chunk.token_count,
                    chunk.token_count_method,
                    chunk.char_start,
                    chunk.char_end,
                    chunk.injected_context_prefix,
                    chunk.domain,
                    chunk.skill,
                    chunk.difficulty,
                    json.dumps(chunk.role_tags),
                    chunk.source.model_dump_json(),
                    chunk.review_status,
                    chunk.visibility,
                    chunk.contains_reference_answer,
                    chunk.content_hash,
                    chunk.embedding_text_hash,
                    chunk.parent_document_hash,
                    chunk.chunking_strategy,
                    chunk.schema_version,
                ),
            )


class IngestionRunRepository:
    """Audit repository for Phase 4.7 ingestion_runs tracking."""

    @staticmethod
    async def create_run(
        conn: AsyncConnection,
        dataset_fingerprint: str,
        provider: str,
        model: str,
        dimensions: int,
        expected_count: int,
    ) -> str:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.ingestion_runs (
                    dataset_fingerprint, embedding_provider, embedding_model,
                    embedding_dimensions, execution_status, expected_record_count
                )
                VALUES (%s, %s, %s, %s, 'running', %s)
                RETURNING ingestion_run_id::text;
                """,
                (dataset_fingerprint, provider, model, dimensions, expected_count),
            )
            row = await cur.fetchone()
        return str(row[0])

    @staticmethod
    async def finish_run(
        conn: AsyncConnection,
        run_id: str,
        status: str,
        success_count: int,
        failed_count: int,
        skipped_count: int,
        error_metadata: dict[str, Any] | None = None,
    ) -> None:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE interviewforge.ingestion_runs
                SET execution_status = %s,
                    successful_record_count = %s,
                    failed_record_count = %s,
                    skipped_record_count = %s,
                    completed_at = NOW(),
                    sanitized_error_metadata = %s::jsonb
                WHERE ingestion_run_id = %s::uuid;
                """,
                (status, success_count, failed_count, skipped_count, json.dumps(error_metadata or {}), run_id),
            )
