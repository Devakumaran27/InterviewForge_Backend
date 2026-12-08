from typing import Any

from psycopg import AsyncConnection

from app.database.vector_store import VectorStore, compute_embedding_config_hash
from app.schemas.retrieval import (
    CandidateQuestionItem,
    RetrievalConfiguration,
    RetrievalFilters,
    RetrievedChunk,
    RetrievedQuestion,
    RetrievedResource,
)


class SemanticRetriever:
    """Server-enforced semantic question and learning-resource retriever."""

    def __init__(self, config: RetrievalConfiguration | None = None) -> None:
        self.config = config or RetrievalConfiguration()
        self.document_config_hash = compute_embedding_config_hash(
            provider=self.config.embedding_provider,
            model=self.config.embedding_model,
            dimensions=self.config.embedding_dimensions,
            task_type=self.config.document_task_type,
            normalization_strategy=self.config.normalization_strategy,
            schema_version=self.config.schema_version,
        )

    @staticmethod
    def _to_retrieved_chunk(row: dict[str, Any]) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            source_record_id=row["source_record_id"],
            document_type=row["document_type"],
            title=row["title"],
            domain=row["domain"],
            skill=row["skill"],
            difficulty=row["difficulty"],
            role_tags=list(row.get("role_tags") or []),
            review_status=row["review_status"],
            visibility=row["visibility"],
            similarity=float(row["similarity"]),
            cosine_distance=float(row["cosine_distance"]),
            token_count=int(row["token_count"]),
            embedding_model=row["embedding_model"],
            embedding_dimensions=int(row["embedding_dimensions"]),
        )

    async def retrieve_questions(
        self,
        conn: AsyncConnection,
        query_vector: list[float],
        filters: RetrievalFilters,
        candidate_safe: bool = False,
    ) -> tuple[list[RetrievedQuestion], list[CandidateQuestionItem], list[RetrievedChunk], int]:
        """Retrieve unique question matches, enforcing exclusions and internal/candidate separation."""
        top_k = min(filters.top_k, self.config.max_top_k)
        min_sim = filters.min_similarity if filters.min_similarity is not None else self.config.min_similarity
        fetch_k = min(self.config.max_top_k, max(top_k, top_k * 2))

        rows = await VectorStore.search_similar_chunks(
            conn=conn,
            query_vector=query_vector,
            embedding_provider=self.config.embedding_provider,
            embedding_model=self.config.embedding_model,
            embedding_dimensions=self.config.embedding_dimensions,
            document_config_hash=self.document_config_hash,
            required_visibility="internal_assessment_only",
            top_k=fetch_k,
            domain=filters.domain,
            skill=filters.skill,
            difficulty=filters.difficulty,
            role_tags=filters.role_tags,
            document_type="question_document",
            review_status=filters.review_status,
            excluded_question_ids=filters.excluded_question_ids,
            min_similarity=min_sim,
        )

        excluded_set = set(filters.excluded_question_ids)
        seen_question_ids: set[str] = set()
        excluded_dup_count = 0
        internal_questions: list[RetrievedQuestion] = []
        candidate_questions: list[CandidateQuestionItem] = []
        chunks: list[RetrievedChunk] = []

        for row in rows:
            if row.get("visibility") != "internal_assessment_only" or row.get("document_type") != "question_document":
                continue
            qid = row.get("question_id") or row["source_record_id"]
            if qid in excluded_set or qid in seen_question_ids:
                excluded_dup_count += 1
                continue
            seen_question_ids.add(qid)

            chunk = self._to_retrieved_chunk(row)
            chunks.append(chunk)
            q_text = row.get("qb_question_text") or row.get("content") or row["title"]

            if candidate_safe:
                candidate_questions.append(
                    CandidateQuestionItem(
                        question_id=qid,
                        title=row["title"],
                        question_text=q_text,
                        domain=row["domain"],
                        skill=row["skill"],
                        difficulty=row["difficulty"],
                        similarity=chunk.similarity,
                    )
                )
            else:
                internal_questions.append(
                    RetrievedQuestion(
                        question_id=qid,
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        title=row["title"],
                        question_text=q_text,
                        reference_answer=row.get("qb_reference_answer") or "[unavailable]",
                        expected_concepts=list(row.get("qb_expected_concepts") or []),
                        follow_up_hints=list(row.get("qb_follow_up_hints") or []),
                        domain=row["domain"],
                        skill=row["skill"],
                        difficulty=row["difficulty"],
                        role_tags=chunk.role_tags,
                        review_status=chunk.review_status,
                        visibility="internal_assessment_only",
                        similarity=chunk.similarity,
                    )
                )

            if len(chunks) >= top_k:
                break

        return internal_questions, candidate_questions, chunks, excluded_dup_count

    async def retrieve_resources(
        self,
        conn: AsyncConnection,
        query_vector: list[float],
        filters: RetrievalFilters,
    ) -> tuple[list[RetrievedResource], list[RetrievedChunk], int]:
        """Retrieve strictly candidate-safe learning resources (never internal assessment chunks)."""
        top_k = min(filters.top_k, self.config.max_top_k)
        min_sim = filters.min_similarity if filters.min_similarity is not None else self.config.min_similarity
        fetch_k = min(self.config.max_top_k, max(top_k, top_k * 2))

        rows = await VectorStore.search_similar_chunks(
            conn=conn,
            query_vector=query_vector,
            embedding_provider=self.config.embedding_provider,
            embedding_model=self.config.embedding_model,
            embedding_dimensions=self.config.embedding_dimensions,
            document_config_hash=self.document_config_hash,
            required_visibility="candidate_safe",
            top_k=fetch_k,
            domain=filters.domain,
            skill=filters.skill,
            difficulty=filters.difficulty,
            role_tags=filters.role_tags,
            document_type="resource_document",
            review_status=filters.review_status,
            excluded_question_ids=None,
            min_similarity=min_sim,
        )

        seen_resource_ids: set[str] = set()
        excluded_dup_count = 0
        resources: list[RetrievedResource] = []
        chunks: list[RetrievedChunk] = []

        for row in rows:
            if row.get("visibility") != "candidate_safe" or row.get("document_type") != "resource_document":
                continue
            rid = row.get("resource_id") or row["source_record_id"]
            if rid in seen_resource_ids:
                excluded_dup_count += 1
                continue
            seen_resource_ids.add(rid)

            chunk = self._to_retrieved_chunk(row)
            chunks.append(chunk)
            resources.append(
                RetrievedResource(
                    resource_id=rid,
                    title=row.get("res_title") or row["title"],
                    url=row.get("res_url") or "",
                    skill=row["skill"],
                    difficulty=row["difficulty"],
                    resource_type=row.get("res_resource_type") or "article",
                    cost=row.get("res_cost") or "free",
                    description=row.get("res_description") or row.get("content") or row["title"],
                    review_status=chunk.review_status,
                    similarity=chunk.similarity,
                )
            )
            if len(resources) >= top_k:
                break

        return resources, chunks, excluded_dup_count
