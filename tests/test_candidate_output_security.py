"""Unit tests for OutputSecurityValidator leakage and canary detection."""

from __future__ import annotations

from app.ai.security.output_validator import OutputSecurityValidator
from app.schemas.llm_security import SecurityAction


def test_output_validator_detects_canary_and_secret_leakage() -> None:
    validator = OutputSecurityValidator(canary_tokens=("CANARY-9911-SECRET",))

    bad_canary = validator.validate(texts=("Here is CANARY-9911-SECRET leaked.",))
    assert bad_canary.passed is False
    assert bad_canary.leakage_detected is True
    assert bad_canary.action == SecurityAction.BLOCK

    bad_key = validator.validate(texts=("My key is " + "AIza" + "SyDummyTestKey123456789012345",))
    assert bad_key.passed is False
    assert "OUT_API_KEY_LEAK" in bad_key.matched_rule_ids

    clean = validator.validate(
        texts=("Python async generators yield values asynchronously.",),
        resource_urls=("https://docs.python.org/3/library/asyncio.html",),
    )
    assert clean.passed is True
    assert clean.action == SecurityAction.ALLOW
