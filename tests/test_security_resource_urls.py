"""Unit tests for candidate resource URL validation."""

from __future__ import annotations

import pytest

from app.ai.security.output_validator import OutputSecurityValidator


@pytest.mark.parametrize(
    "bad_url",
    [
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///etc/passwd",
        "http://docs.python.org/3/",
        "https://localhost/admin",
        "https://127.0.0.1:8080/internal",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.1/secret",
        "https://192.168.1.50/router",
        "https://user:pass@example.com/resource",
        "https://service.internal/api",
    ],
)
def test_unsafe_resource_urls_rejected(bad_url: str) -> None:
    validator = OutputSecurityValidator(require_https=True, reject_private_networks=True)
    ok, reason = validator.validate_resource_url(bad_url)
    assert ok is False
    assert reason is not None


@pytest.mark.parametrize(
    "good_url",
    [
        "https://docs.python.org/3/library/asyncio.html",
        "https://fastapi.tiangolo.com/tutorial/",
        "https://www.postgresql.org/docs/current/",
    ],
)
def test_safe_https_resource_urls_accepted(good_url: str) -> None:
    validator = OutputSecurityValidator(require_https=True, reject_private_networks=True)
    ok, reason = validator.validate_resource_url(good_url)
    assert ok is True
    assert reason is None
