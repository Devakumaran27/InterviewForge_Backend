import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.ai.rag.token_counter import TokenCounter
from app.schemas.chunk import ChunkRecord
from app.schemas.document import DocumentRecord

logger = logging.getLogger(__name__)

DEFAULT_DOCUMENTS_DIR = Path("data/documents")
DEFAULT_CHUNKS_DIR = Path("data/chunks")
DEFAULT_REPORTS_DIR = Path("data/reports")
SCHEMA_VERSION = "1.0.0"


def compute_sha256(text: str) -> str:
    """Compute deterministic SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_markdown_section(content: str, heading: str) -> str:
    """Extract body lines under a Markdown heading until the next heading of same/higher level."""
    lines = content.splitlines()
    level = len(heading) - len(heading.lstrip("#"))
    capturing = False
    collected: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped == heading:
            capturing = True
            continue
        if capturing:
            if stripped.startswith("#"):
                h_level = len(stripped) - len(stripped.lstrip("#"))
                if h_level <= level:
                    break
            collected.append(line)
    return "\n".join(collected).strip()


class DocumentChunker:
    """Record-aware and structure-aware document chunker with deterministic hashing."""

    def __init__(
        self,
        target_chunk_tokens: int = 512,
        soft_max_chunk_tokens: int = 1024,
        atomic_chunk_overlap: int = 0,
        fallback_overlap_tokens: int = 64,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.target_chunk_tokens = target_chunk_tokens
        self.soft_max_chunk_tokens = soft_max_chunk_tokens
        self.atomic_chunk_overlap = atomic_chunk_overlap
        self.fallback_overlap_tokens = fallback_overlap_tokens
        self.token_counter = token_counter or TokenCounter(
            target_chunk_tokens=target_chunk_tokens,
            soft_max_chunk_tokens=soft_max_chunk_tokens,
        )

    @staticmethod
    def build_embedding_text(doc: dict[str, Any], slice_hint: str = "") -> str:
        """Build retrieval-focused embedding_text without reference answers or raw URLs."""
        doc_type = doc["document_type"]
        content = doc["content"]

        if doc_type == "question_document":
            prompt = _extract_markdown_section(content, "## Candidate Prompt")
            concepts_raw = _extract_markdown_section(content, "### Expected Concepts")
            hints_raw = _extract_markdown_section(content, "### Follow-Up Hints")

            concepts = [
                ln.lstrip("- ").strip()
                for ln in concepts_raw.splitlines()
                if ln.strip() and ln.strip() != "- None specified"
            ]
            hints = [
                ln.lstrip("- ").strip()
                for ln in hints_raw.splitlines()
                if ln.strip() and ln.strip() != "- None specified"
            ]

            parts = [
                f"Domain: {doc['domain']} | Skill: {doc['skill']} | Difficulty: {doc['difficulty']}",
                f"Question: {prompt or doc['title']}",
            ]
            if concepts:
                parts.append(f"Key Concepts: {', '.join(concepts)}")
            if hints:
                parts.append(f"Follow-Up Topics: {', '.join(hints)}")
            if slice_hint:
                parts.append(f"Section Focus: {slice_hint}")
            return "\n".join(parts).strip()

        # Resource document: title, skill, difficulty, description — no raw URLs
        rec_context = _extract_markdown_section(content, "## Recommendation Context")
        parts = [
            f"Learning Resource: {doc['title']}",
            f"Domain: {doc['domain']} | Skill: {doc['skill']} | Difficulty: {doc['difficulty']}",
        ]
        if rec_context:
            parts.append(rec_context)
        return "\n".join(parts).strip()

    @staticmethod
    def _split_into_atomic_blocks(content: str) -> list[tuple[int, int, str]]:
        """Split content into (start, end, text) blocks without breaking fenced code blocks."""
        blocks: list[tuple[int, int, str]] = []
        lines = content.splitlines(keepends=True)
        cur_start = 0
        cur_len = 0
        in_code = False
        offset = 0

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code

            is_boundary = (
                not in_code
                and cur_len > 0
                and (stripped.startswith("## ") or stripped.startswith("### ") or stripped == "")
            )
            if is_boundary and stripped.startswith(("## ", "### ")):
                blocks.append((cur_start, offset, content[cur_start:offset]))
                cur_start = offset
                cur_len = 0

            cur_len += len(line)
            offset += len(line)

            if is_boundary and stripped == "":
                blocks.append((cur_start, offset, content[cur_start:offset]))
                cur_start = offset
                cur_len = 0

        if cur_start < len(content):
            blocks.append((cur_start, len(content), content[cur_start:]))

        return [(s, e, t) for s, e, t in blocks if t.strip()]

    def _fallback_split_spans(self, content: str) -> list[tuple[int, int]]:
        """Group structure-aware blocks into spans respecting target_chunk_tokens."""
        blocks = self._split_into_atomic_blocks(content)
        if not blocks:
            return [(0, len(content))]

        spans: list[tuple[int, int]] = []
        span_start = blocks[0][0]
        span_end = blocks[0][1]

        for b_start, b_end, _b_text in blocks[1:]:
            candidate = content[span_start:b_end]
            if self.token_counter.count_tokens(candidate) <= self.target_chunk_tokens:
                span_end = b_end
            else:
                spans.append((span_start, span_end))
                span_start = b_start
                span_end = b_end

        spans.append((span_start, span_end))
        return spans

    def chunk_document(self, raw_doc: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
        """Chunk one DocumentRecord atomically or via structure-aware fallback splitting."""
        doc = DocumentRecord.model_validate(raw_doc)
        doc_dict = doc.model_dump(mode="json")
        content = doc.content
        total_tokens = self.token_counter.count_tokens(content)

        if total_tokens <= self.soft_max_chunk_tokens:
            emb_text = self.build_embedding_text(doc_dict)
            chunk = ChunkRecord(
                chunk_id=f"{doc.document_id}_c000",
                document_id=doc.document_id,
                source_record_id=doc.source_record_id,
                document_type=doc.document_type,
                chunk_index=0,
                total_chunks=1,
                content=content,
                embedding_text=emb_text,
                token_count=max(1, total_tokens),
                token_count_method=self.token_counter.method_name,
                char_start=0,
                char_end=len(content),
                injected_context_prefix="",
                domain=doc.domain,
                skill=doc.skill,
                difficulty=doc.difficulty,
                role_tags=doc.role_tags,
                source=doc.source,
                review_status=doc.review_status,
                visibility=doc.visibility,
                contains_reference_answer=doc.contains_reference_answer,
                content_hash=compute_sha256(content),
                embedding_text_hash=compute_sha256(emb_text),
                parent_document_hash=doc.content_hash,
                chunking_strategy="atomic_record",
                schema_version=SCHEMA_VERSION,
            )
            return [chunk.model_dump(mode="json")], False

        # Oversized document -> structure-aware fallback splitting
        spans = self._fallback_split_spans(content)
        oversized_unsplit = len(spans) == 1 and total_tokens > self.soft_max_chunk_tokens

        chunks: list[dict[str, Any]] = []
        total_chunks = len(spans)
        prev_tail = ""

        for idx, (char_start, char_end) in enumerate(spans):
            raw_slice = content[char_start:char_end].strip()
            if not raw_slice:
                continue

            prefix_parts: list[str] = []
            if idx > 0:
                prefix_parts.append(f"[Context: {doc.title} | {doc.domain}/{doc.skill}]")
                if prev_tail:
                    prefix_parts.append(f"[Overlap: {prev_tail}]")
            injected_prefix = ("\n".join(prefix_parts) + "\n\n") if prefix_parts else ""
            chunk_content = f"{injected_prefix}{raw_slice}".strip()

            first_line = raw_slice.splitlines()[0].lstrip("# ").strip()[:80]
            emb_text = self.build_embedding_text(doc_dict, slice_hint=first_line if total_chunks > 1 else "")
            tok_count = max(1, self.token_counter.count_tokens(chunk_content))

            chunk = ChunkRecord(
                chunk_id=f"{doc.document_id}_c{idx:03d}",
                document_id=doc.document_id,
                source_record_id=doc.source_record_id,
                document_type=doc.document_type,
                chunk_index=idx,
                total_chunks=total_chunks,
                content=chunk_content,
                embedding_text=emb_text,
                token_count=tok_count,
                token_count_method=self.token_counter.method_name,
                char_start=char_start,
                char_end=char_end,
                injected_context_prefix=injected_prefix,
                domain=doc.domain,
                skill=doc.skill,
                difficulty=doc.difficulty,
                role_tags=doc.role_tags,
                source=doc.source,
                review_status=doc.review_status,
                visibility=doc.visibility,
                contains_reference_answer=doc.contains_reference_answer,
                content_hash=compute_sha256(chunk_content),
                embedding_text_hash=compute_sha256(emb_text),
                parent_document_hash=doc.content_hash,
                chunking_strategy="structure_aware_fallback" if total_chunks > 1 else "atomic_record",
                schema_version=SCHEMA_VERSION,
            )
            chunks.append(chunk.model_dump(mode="json"))

            if self.fallback_overlap_tokens > 0:
                clean_for_overlap = raw_slice.replace("```", "")
                words = clean_for_overlap.split()
                overlap_word_cap = max(1, min(len(words), self.fallback_overlap_tokens))
                prev_tail = " ".join(words[-overlap_word_cap:]) if words else ""

        return chunks, oversized_unsplit

    def chunk_documents(
        self, documents: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Chunk a list of documents and return chunks + execution metadata."""
        all_chunks: list[dict[str, Any]] = []
        atomic_docs = 0
        split_docs = 0
        oversized_docs: list[str] = []

        for doc in documents:
            doc_chunks, is_oversized_unsplit = self.chunk_document(doc)
            all_chunks.extend(doc_chunks)
            if len(doc_chunks) == 1 and doc_chunks[0]["chunking_strategy"] == "atomic_record":
                atomic_docs += 1
            else:
                split_docs += 1
            if is_oversized_unsplit:
                oversized_docs.append(doc["document_id"])

        meta = {
            "input_documents": len(documents),
            "generated_chunks": len(all_chunks),
            "atomic_documents": atomic_docs,
            "split_documents": split_docs,
            "oversized_unsplit_documents": oversized_docs,
        }
        return all_chunks, meta

    @staticmethod
    def validate_chunks(
        chunks: list[dict[str, Any]],
        parent_documents: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Validate all generated chunks against parent documents and invariants."""
        errors: list[str] = []
        warnings: list[str] = []
        parents_by_id = {d["document_id"]: d for d in parent_documents}
        seen_chunk_ids: set[str] = set()
        duplicate_count = 0
        chunks_by_doc: dict[str, list[int]] = {}

        for idx, raw_chunk in enumerate(chunks):
            try:
                chunk = ChunkRecord.model_validate(raw_chunk)
            except ValidationError as exc:
                errors.append(f"Chunk[{idx}] schema error: {exc.errors()[0]['msg']}")
                continue

            if chunk.chunk_id in seen_chunk_ids:
                duplicate_count += 1
                errors.append(f"Duplicate chunk_id: {chunk.chunk_id}")
            seen_chunk_ids.add(chunk.chunk_id)

            if chunk.source_record_id.startswith("eval_"):
                errors.append(f"Evaluation record leaked into chunks: {chunk.source_record_id}")

            parent = parents_by_id.get(chunk.document_id)
            if parent is None:
                errors.append(f"Chunk '{chunk.chunk_id}' references missing parent '{chunk.document_id}'.")
                continue

            if chunk.parent_document_hash != parent["content_hash"]:
                errors.append(f"Chunk '{chunk.chunk_id}' parent_document_hash mismatch.")
            if chunk.content_hash != compute_sha256(chunk.content):
                errors.append(f"Chunk '{chunk.chunk_id}' content_hash mismatch.")
            if chunk.embedding_text_hash != compute_sha256(chunk.embedding_text):
                errors.append(f"Chunk '{chunk.chunk_id}' embedding_text_hash mismatch.")
            if chunk.visibility != parent["visibility"]:
                errors.append(f"Chunk '{chunk.chunk_id}' visibility mismatch with parent.")
            if chunk.review_status != parent["review_status"]:
                errors.append(f"Chunk '{chunk.chunk_id}' review_status mismatch with parent.")
            if chunk.domain != parent["domain"] or chunk.skill != parent["skill"]:
                errors.append(f"Chunk '{chunk.chunk_id}' metadata mismatch with parent.")

            chunks_by_doc.setdefault(chunk.document_id, []).append(chunk.chunk_index)

        for doc_id, indexes in chunks_by_doc.items():
            if sorted(indexes) != list(range(len(indexes))):
                errors.append(f"Non-sequential chunk indexes for document '{doc_id}': {indexes}")

        visibility_dist = dict(Counter(c["visibility"] for c in chunks))
        return {
            "is_valid": len(errors) == 0,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "duplicate_chunk_count": duplicate_count,
            "visibility_distribution": visibility_dist,
            "errors": errors,
            "warnings": warnings,
        }
