import hashlib
import re

from app.schemas.retrieval import RetrievalQuery, RetrievalRequest

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b")
_SECRET_RE = re.compile(r"(?:AIza[0-9A-Za-z_-]{10,}|postgresql://[^\s]+|postgres://[^\s]+)")
_WHITESPACE_RE = re.compile(r"\s+")


def _sanitize_fragment(text: str | None, max_len: int) -> str | None:
    if text is None:
        return None
    cleaned = _SECRET_RE.sub("[redacted]", text)
    cleaned = _EMAIL_RE.sub("[redacted]", cleaned)
    cleaned = _PHONE_RE.sub("[redacted]", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return None
    return cleaned[:max_len].strip()


class RetrievalQueryBuilder:
    """Deterministic, PII-safe semantic retrieval query builder (no LLM required)."""

    @staticmethod
    def build(request: RetrievalRequest) -> RetrievalQuery:
        """Construct a concise deterministic RetrievalQuery from structured interview context."""
        job_role = _sanitize_fragment(request.job_role, 120)
        required_competency = _sanitize_fragment(request.required_competency, 200)
        domain = _sanitize_fragment(request.filters.domain, 100)
        target_skill = _sanitize_fragment(request.target_skill or request.filters.skill, 120)
        difficulty = request.difficulty or request.filters.difficulty
        knowledge_gap = _sanitize_fragment(request.knowledge_gap, 300)
        explicit_query = _sanitize_fragment(request.explicit_query, 500)

        parts: list[str] = []
        if explicit_query:
            parts.append(explicit_query)
        else:
            if not any([job_role, required_competency, domain, target_skill, difficulty, knowledge_gap]):
                raise ValueError("RetrievalRequest must provide at least one non-empty query or filter field.")
            purpose_label = {
                "internal_assessment": "Technical interview question and assessment criteria",
                "candidate_question": "Technical interview question",
                "candidate_resource": "Learning resource and study guide",
            }[request.retrieval_purpose]
            parts.append(f"Purpose: {purpose_label}")
            if job_role:
                parts.append(f"Role: {job_role}")
            if domain:
                parts.append(f"Domain: {domain}")
            if required_competency:
                parts.append(f"Competency: {required_competency}")
            if target_skill:
                parts.append(f"Skill: {target_skill}")
            if difficulty:
                parts.append(f"Difficulty: {difficulty}")
            if knowledge_gap:
                parts.append(f"Topic: {knowledge_gap}")

        query_text = " | ".join(parts).strip()
        if len(query_text) < 3:
            raise ValueError("RetrievalRequest must provide at least one non-empty query or filter field.")
        if len(query_text) > 1000:
            query_text = query_text[:1000].strip()

        query_text_hash = hashlib.sha256(query_text.encode("utf-8")).hexdigest()
        return RetrievalQuery(
            query_text=query_text,
            query_text_hash=query_text_hash,
            job_role=job_role,
            required_competency=required_competency,
            target_skill=target_skill,
            difficulty=difficulty,
            knowledge_gap=knowledge_gap,
            retrieval_purpose=request.retrieval_purpose,
        )
