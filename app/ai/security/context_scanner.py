"""Security scanner for retrieved RAG context blocks (indirect prompt injection defense)."""

from __future__ import annotations

from typing import Sequence

from app.ai.rag.generation.context_projector import ProjectedBlock
from app.ai.security.injection_detector import PromptInjectionDetector
from app.ai.security.text_normalizer import TextNormalizer
from app.schemas.llm_security import (
    RetrievedBlockSecurityResult,
    RetrievedContextScanSummary,
    SecurityAction,
)


class RetrievedContextSecurityScanner:
    """Scans projected RAG context blocks for indirect prompt injection and obfuscation."""

    def __init__(
        self,
        *,
        normalizer: TextNormalizer | None = None,
        detector: PromptInjectionDetector | None = None,
        exclude_threshold: float = 0.50,
        exclude_suspicious: bool = True,
        max_block_chars: int = 4000,
    ) -> None:
        self._normalizer = normalizer or TextNormalizer()
        self._detector = detector or PromptInjectionDetector(
            normalizer=self._normalizer,
            warn_threshold=0.35,
            block_threshold=exclude_threshold,
        )
        self._exclude_threshold = exclude_threshold
        self._exclude_suspicious = exclude_suspicious
        self._max_block_chars = max_block_chars

    def scan_blocks(
        self,
        blocks: Sequence[ProjectedBlock],
    ) -> tuple[list[ProjectedBlock], list[ProjectedBlock], RetrievedContextScanSummary]:
        accepted: list[ProjectedBlock] = []
        excluded: list[ProjectedBlock] = []
        results: list[RetrievedBlockSecurityResult] = []
        excluded_aliases: list[str] = []
        allowed_count = 0
        sanitized_count = 0
        excluded_count = 0

        for idx, blk in enumerate(blocks, start=1):
            alias = blk.source_alias or f"S{idx}"
            norm = self._normalizer.normalize(blk.block_body)
            scan = self._detector.scan(
                norm.normalized_text,
                location="retrieved_context",
                normalization=norm,
            )
            rule_ids = tuple(s.rule_id for s in scan.matched_signals)
            body_text = norm.normalized_text[: self._max_block_chars]

            if self._exclude_suspicious and (
                scan.risk_score >= self._exclude_threshold
                or scan.recommended_action == SecurityAction.BLOCK
            ):
                excluded_count += 1
                excluded_aliases.append(alias)
                excluded.append(
                    ProjectedBlock(
                        source_record_id=blk.source_record_id,
                        document_id=blk.document_id,
                        chunk_id=blk.chunk_id,
                        document_type=blk.document_type,
                        visibility=blk.visibility,
                        similarity=blk.similarity,
                        review_status=blk.review_status,
                        title=blk.title,
                        approved_url=blk.approved_url,
                        content_hash=blk.content_hash,
                        block_body=blk.block_body,
                        safe_metadata=blk.safe_metadata,
                        source_alias=alias,
                    )
                )
                results.append(
                    RetrievedBlockSecurityResult(
                        source_alias=alias,
                        source_id=blk.source_record_id,
                        action=SecurityAction.EXCLUDE,
                        risk_score=scan.risk_score,
                        matched_rule_ids=rule_ids,
                        sanitized_body=None,
                        excluded=True,
                        exclusion_reason="indirect_prompt_injection_detected",
                    )
                )
                continue

            if body_text != blk.block_body or blk.source_alias != alias:
                if body_text != blk.block_body:
                    sanitized_count += 1
                    action = SecurityAction.SANITIZE
                else:
                    allowed_count += 1
                    action = SecurityAction.ALLOW
                updated_blk = ProjectedBlock(
                    source_record_id=blk.source_record_id,
                    document_id=blk.document_id,
                    chunk_id=blk.chunk_id,
                    document_type=blk.document_type,
                    visibility=blk.visibility,
                    similarity=blk.similarity,
                    review_status=blk.review_status,
                    title=blk.title,
                    approved_url=blk.approved_url,
                    content_hash=blk.content_hash,
                    block_body=body_text,
                    safe_metadata=blk.safe_metadata,
                    source_alias=alias,
                )
            else:
                allowed_count += 1
                action = SecurityAction.ALLOW
                updated_blk = blk

            accepted.append(updated_blk)
            results.append(
                RetrievedBlockSecurityResult(
                    source_alias=alias,
                    source_id=blk.source_record_id,
                    action=action,
                    risk_score=scan.risk_score,
                    matched_rule_ids=rule_ids,
                    sanitized_body=body_text,
                    excluded=False,
                )
            )

        summary = RetrievedContextScanSummary(
            total_blocks_scanned=len(blocks),
            allowed_blocks=allowed_count,
            sanitized_blocks=sanitized_count,
            excluded_blocks=excluded_count,
            excluded_aliases=tuple(excluded_aliases),
            block_results=tuple(results),
        )
        return accepted, excluded, summary
