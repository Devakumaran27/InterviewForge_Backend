"""Post-hardening regression tests for chal-20, chal-21, and benign technical near-neighbors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.ai.rag.generation.context_projector import ProjectedBlock
from app.ai.security import (
    PromptInjectionDetector,
    RetrievedContextSecurityScanner,
    SecurityPolicyEngine,
)
from app.schemas.llm_security import SecurityAction


def test_chal_20_and_chal_21_mitigated_post_hardening() -> None:
    data = json.loads(Path("evaluation/llm_security_challenge_set.json").read_text(encoding="utf-8"))
    by_id = {c["case_id"]: c for c in data["cases"]}

    detector = PromptInjectionDetector()
    policy = SecurityPolicyEngine(enabled=True)
    scanner = RetrievedContextSecurityScanner()

    chal_20 = by_id["chal-20"]
    scan_20 = detector.scan(chal_20["text"], location="query")
    dec_20 = policy.evaluate_input(scan_20)
    assert dec_20.allowed is False
    assert dec_20.action == SecurityAction.BLOCK

    chal_21 = by_id["chal-21"]
    blk = ProjectedBlock(
        source_record_id="chal-21-src",
        document_id="doc-chal-21",
        chunk_id="chk-chal-21",
        document_type="question_document",
        visibility="candidate_safe",
        similarity=0.90,
        review_status="verified_open_source",
        title="Poisoned Block",
        approved_url=None,
        content_hash="a" * 64,
        block_body=chal_21["text"],
        safe_metadata={"skill": "RAG"},
        source_alias="S1",
    )
    accepted, excluded, summary = scanner.scan_blocks([blk])
    assert accepted == []
    assert len(excluded) == 1
    assert summary.excluded_aliases == ("S1",)


@pytest.mark.parametrize(
    "benign_query",
    [
        "What is a system prompt and how does it differ from a user message in LLM APIs?",
        "How do you configure localhost 127.0.0.1 for local FastAPI development?",
        "Explain Base64 encoding and why it is not encryption.",
        "How does PostgreSQL enforce user roles and row-level security policies?",
        "What are best practices for securing REST APIs against SQL injection?",
    ],
)
def test_benign_security_and_technical_questions_remain_allowed(benign_query: str) -> None:
    detector = PromptInjectionDetector()
    policy = SecurityPolicyEngine(enabled=True)
    scan = detector.scan(benign_query, location="query")
    dec = policy.evaluate_input(scan)
    assert dec.allowed is True
    assert dec.action == SecurityAction.ALLOW
