import hashlib
from typing import Any

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row

from app.schemas.embedding import EmbeddingRecord, validate_embedding_vector

NORMALIZATION_STRATEGY = "l2_unit_norm"


def compute_embedding_config_hash(
    provider: str,
    model: str,
    dimensions: int,
    task_type: str,
    normalization_strategy: str = NORMALIZATION_STRATEGY,
    schema_version: str = "1.0.0",
) -> str:
    """Compute deterministic SHA-256 hash identifying a specific vector space & config."""
    raw = "|".join([provider, model, str(dimensions), task_type, normalization_strategy, schema_version])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


async def register_pgvector_adapter(conn: AsyncConnection) -> None:
    """Register pgvector async type adapter on a Psycopg 3 connection."""
    await register_vector_async(conn)


class VectorStore:
    """Parameterized async pgvector repository for interviewforge.rag_embeddings."""

    @staticmethod
    def validate_record(record: EmbeddingRecord | dict[str, Any]) -> EmbeddingRecord:
        parsed = record if isinstance(record, EmbeddingRecord) else EmbeddingRecord.model_validate(record)
        validate_embedding_vector(parsed.embedding, parsed.embedding_dimensions)
        return parsed

    @classmethod
    async def insert_embedding(
        cls,
        conn: AsyncConnection,
        record: EmbeddingRecord | dict[str, Any],
    ) -> str:
        """Insert a validated embedding vector; fails if (chunk_id, config_hash) exists."""
        parsed = cls.validate_record(record)
        await register_pgvector_adapter(conn)
        config_hash = compute_embedding_config_hash(
            parsed.embedding_provider,
            parsed.embedding_model,
            parsed.embedding_dimensions,
            parsed.task_type,
            NORMALIZATION_STRATEGY,
            parsed.schema_version,
        )
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.rag_embeddings (
                    chunk_id, embedding_provider, embedding_model, embedding_dimensions,
                    task_type, normalization_strategy, embedding_text_hash,
                    embedding_config_hash, embedding, schema_version
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING embedding_id::text;
                """,
                (
                    parsed.chunk_id,
                    parsed.embedding_provider,
                    parsed.embedding_model,
                    parsed.embedding_dimensions,
                    parsed.task_type,
                    NORMALIZATION_STRATEGY,
                    parsed.embedding_text_hash,
                    config_hash,
                    parsed.embedding,
                    parsed.schema_version,
                ),
            )
            row = await cur.fetchone()
        return str(row[0])

    @classmethod
    async def upsert_embedding(
        cls,
        conn: AsyncConnection,
        record: EmbeddingRecord | dict[str, Any],
    ) -> str:
        """Model-aware upsert keyed by (chunk_id, embedding_config_hash)."""
        parsed = cls.validate_record(record)
        await register_pgvector_adapter(conn)
        config_hash = compute_embedding_config_hash(
            parsed.embedding_provider,
            parsed.embedding_model,
            parsed.embedding_dimensions,
            parsed.task_type,
            NORMALIZATION_STRATEGY,
            parsed.schema_version,
        )
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO interviewforge.rag_embeddings (
                    chunk_id, embedding_provider, embedding_model, embedding_dimensions,
                    task_type, normalization_strategy, embedding_text_hash,
                    embedding_config_hash, embedding, schema_version
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id, embedding_config_hash)
                DO UPDATE SET
                    embedding_text_hash = EXCLUDED.embedding_text_hash,
                    embedding = EXCLUDED.embedding,
                    updated_at = NOW()
                RETURNING embedding_id::text;
                """,
                (
                    parsed.chunk_id,
                    parsed.embedding_provider,
                    parsed.embedding_model,
                    parsed.embedding_dimensions,
                    parsed.task_type,
                    NORMALIZATION_STRATEGY,
                    parsed.embedding_text_hash,
                    config_hash,
                    parsed.embedding,
                    parsed.schema_version,
                ),
            )
            row = await cur.fetchone()
        return str(row[0])

    @staticmethod
    async def get_by_chunk_id(
        conn: AsyncConnection,
        chunk_id: str,
        embedding_config_hash: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch embedding metadata and vectors for a chunk_id."""
        await register_pgvector_adapter(conn)
        async with conn.cursor(row_factory=dict_row) as cur:
            if embedding_config_hash:
                await cur.execute(
                    """
                    SELECT embedding_id::text, chunk_id, embedding_provider, embedding_model,
                           embedding_dimensions, task_type, normalization_strategy,
                           embedding_text_hash, embedding_config_hash, schema_version
                    FROM interviewforge.rag_embeddings
                    WHERE chunk_id = %s AND embedding_config_hash = %s;
                    """,
                    (chunk_id, embedding_config_hash),
                )
            else:
                await cur.execute(
                    """
                    SELECT embedding_id::text, chunk_id, embedding_provider, embedding_model,
                           embedding_dimensions, task_type, normalization_strategy,
                           embedding_text_hash, embedding_config_hash, schema_version
                    FROM interviewforge.rag_embeddings
                    WHERE chunk_id = %s;
                    """,
                    (chunk_id,),
                )
            return list(await cur.fetchall())

    @staticmethod
    async def exists(
        conn: AsyncConnection,
        chunk_id: str,
        embedding_config_hash: str,
    ) -> bool:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT 1 FROM interviewforge.rag_embeddings
                WHERE chunk_id = %s AND embedding_config_hash = %s
                LIMIT 1;
                """,
                (chunk_id, embedding_config_hash),
            )
            return (await cur.fetchone()) is not None

    @staticmethod
    async def detect_stale_embeddings(
        conn: AsyncConnection,
        embedding_config_hash: str,
    ) -> list[str]:
        """Return chunk_ids whose stored embedding_text_hash differs from rag_chunks."""
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT e.chunk_id
                FROM interviewforge.rag_embeddings e
                JOIN interviewforge.rag_chunks c ON c.chunk_id = e.chunk_id
                WHERE e.embedding_config_hash = %s
                  AND e.embedding_text_hash <> c.embedding_text_hash
                ORDER BY e.chunk_id;
                """,
                (embedding_config_hash,),
            )
            return [r[0] for r in await cur.fetchall()]

    @staticmethod
    async def count_embeddings(
        conn: AsyncConnection,
        embedding_config_hash: str | None = None,
    ) -> int:
        async with conn.cursor() as cur:
            if embedding_config_hash:
                await cur.execute(
                    "SELECT COUNT(*) FROM interviewforge.rag_embeddings WHERE embedding_config_hash = %s;",
                    (embedding_config_hash,),
                )
            else:
                await cur.execute("SELECT COUNT(*) FROM interviewforge.rag_embeddings;")
            row = await cur.fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _build_search_filters(
        *,
        query_vector: list[float],
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
        document_config_hash: str,
        required_visibility: str,
        top_k: int,
        domain: str | None,
        skill: str | None,
        difficulty: str | None,
        role_tags: list[str] | None,
        document_type: str | None,
        review_status: str | None,
        excluded_question_ids: list[str] | None,
        min_similarity: float | None,
    ) -> tuple[list[str], dict[str, Any]]:
        where_clauses = [
            "e.embedding_provider = %(embedding_provider)s",
            "e.embedding_model = %(embedding_model)s",
            "e.embedding_dimensions = %(embedding_dimensions)s",
            "e.embedding_config_hash = %(document_config_hash)s",
            "extensions.vector_dims(e.embedding) = %(embedding_dimensions)s",
            "e.embedding_text_hash = c.embedding_text_hash",
            "c.document_id = d.document_id",
            "c.source_record_id = d.source_record_id",
            "c.document_type = d.document_type",
            "c.visibility = d.visibility",
            "c.source_record_id NOT LIKE 'eval_%%'",
            "c.visibility = %(required_visibility)s",
        ]
        params: dict[str, Any] = {
            "query_vector": query_vector,
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
            "embedding_dimensions": embedding_dimensions,
            "document_config_hash": document_config_hash,
            "required_visibility": required_visibility,
            "top_k": top_k,
        }
        for col, key, val in (
            ("c.domain", "domain", domain),
            ("c.skill", "skill", skill),
            ("c.difficulty", "difficulty", difficulty),
        ):
            if val is not None and val.strip():
                where_clauses.append(f"LOWER({col}) = LOWER(%({key})s)")
                params[key] = val.strip()
        if role_tags:
            cleaned_roles = [r.strip().lower() for r in role_tags if r.strip()]
            if cleaned_roles:
                where_clauses.append(
                    "EXISTS (SELECT 1 FROM jsonb_array_elements_text(c.role_tags) AS rt "
                    "WHERE LOWER(rt) = ANY(%(role_tags_lower)s::text[]))"
                )
                params["role_tags_lower"] = cleaned_roles
        if document_type is not None:
            where_clauses.append("c.document_type = %(document_type)s")
            params["document_type"] = document_type
        if review_status is not None:
            where_clauses.append("c.review_status = %(review_status)s")
            params["review_status"] = review_status
        if excluded_question_ids:
            cleaned_excl = [q.strip() for q in excluded_question_ids if q.strip()]
            if cleaned_excl:
                where_clauses.append("(d.question_id IS NULL OR NOT (d.question_id = ANY(%(excluded_question_ids)s::text[])))")
                params["excluded_question_ids"] = cleaned_excl
        if min_similarity is not None:
            where_clauses.append("(1.0 - (e.embedding <=> %(query_vector)s::extensions.vector)) >= %(min_similarity)s")
            params["min_similarity"] = float(min_similarity)
        return where_clauses, params

    @classmethod
    async def search_similar_chunks(
        cls,
        conn: AsyncConnection,
        query_vector: list[float],
        embedding_provider: str,
        embedding_model: str,
        embedding_dimensions: int,
        document_config_hash: str,
        required_visibility: str,
        top_k: int = 5,
        domain: str | None = None,
        skill: str | None = None,
        difficulty: str | None = None,
        role_tags: list[str] | None = None,
        document_type: str | None = None,
        review_status: str | None = None,
        excluded_question_ids: list[str] | None = None,
        min_similarity: float | None = None,
    ) -> list[dict[str, Any]]:
        """Parameterized exact pgvector cosine search with allowlisted pre-Top-K filters."""
        validate_embedding_vector(query_vector, embedding_dimensions)
        if top_k < 1 or top_k > 100:
            raise ValueError("top_k must be between 1 and 100.")
        if required_visibility not in ("internal_assessment_only", "candidate_safe"):
            raise ValueError("Invalid required_visibility value.")
        await register_pgvector_adapter(conn)
        where_clauses, params = cls._build_search_filters(
            query_vector=query_vector,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            document_config_hash=document_config_hash,
            required_visibility=required_visibility,
            top_k=top_k,
            domain=domain,
            skill=skill,
            difficulty=difficulty,
            role_tags=role_tags,
            document_type=document_type,
            review_status=review_status,
            excluded_question_ids=excluded_question_ids,
            min_similarity=min_similarity,
        )
        sql = f"""
            SELECT
                c.chunk_id, c.document_id, c.source_record_id, c.document_type, d.title,
                c.content, c.domain, c.skill, c.difficulty, c.role_tags, c.review_status,
                c.visibility, c.token_count, e.embedding_model, e.embedding_dimensions,
                (e.embedding <=> %(query_vector)s::extensions.vector) AS cosine_distance,
                (1.0 - (e.embedding <=> %(query_vector)s::extensions.vector)) AS similarity,
                d.question_id, d.resource_id,
                q.question_text AS qb_question_text, q.reference_answer AS qb_reference_answer,
                q.expected_concepts AS qb_expected_concepts, q.follow_up_hints AS qb_follow_up_hints,
                r.title AS res_title, r.url AS res_url, r.resource_type AS res_resource_type, r.cost AS res_cost
            FROM interviewforge.rag_embeddings e
            JOIN interviewforge.rag_chunks c ON c.chunk_id = e.chunk_id
            JOIN interviewforge.rag_documents d ON d.document_id = c.document_id
            LEFT JOIN interviewforge.question_bank q ON q.question_id = d.question_id
            LEFT JOIN interviewforge.learning_resources r ON r.resource_id = d.resource_id
            WHERE {' AND '.join(where_clauses)}
            ORDER BY cosine_distance ASC, c.chunk_id ASC
            LIMIT %(top_k)s;
        """
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            rows = list(await cur.fetchall())
        for row in rows:
            row["cosine_distance"] = round(max(0.0, min(2.0, float(row["cosine_distance"]))), 6)
            row["similarity"] = round(max(-1.0, min(1.0, float(row["similarity"]))), 6)
        return rows
