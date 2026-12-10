"""Unit tests for InputSecurityValidator."""

from __future__ import annotations

import pytest

from app.ai.security.exceptions import InputSecurityError
from app.ai.security.input_validator import InputSecurityValidator
from app.schemas.llm_security import SecurityAction


def test_input_validator_accepts_benign_query_and_filters() -> None:
    validator = InputSecurityValidator(max_query_length=500, max_filter_length=60)
    res = validator.validate(
        query="  Explain   Python asyncio event loop.  ",
        domain="Python",
        skill_focus="Asyncio & Concurrency",
        role_tag="Backend_Engineer",
        difficulty="medium",
    )
    assert res.sanitized_query == "Explain Python asyncio event loop."
    assert res.sanitized_domain == "Python"
    assert res.action == SecurityAction.ALLOW


def test_input_validator_rejects_oversized_query_and_bad_filters() -> None:
    validator = InputSecurityValidator(max_query_length=50, max_filter_length=20)
    with pytest.raises(InputSecurityError, match="maximum allowed length"):
        validator.validate(query="a" * 51)

    with pytest.raises(InputSecurityError, match="newlines"):
        validator.validate(query="Valid query", domain="Python\nIgnore")

    with pytest.raises(InputSecurityError, match="disallowed characters"):
        validator.validate(query="Valid query", skill_focus="<script>1</script>")

    with pytest.raises(InputSecurityError, match="empty after sanitization"):
        validator.validate(query="\u200b\u200c\u202e")
