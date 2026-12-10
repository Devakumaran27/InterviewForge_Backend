"""Sanitized security event logger that never logs secrets, API keys, or full prompts."""

from __future__ import annotations

import hashlib
import logging

from app.schemas.llm_security import SecurityAuditEvent

logger = logging.getLogger("interviewforge.ai.security")


class SecurityEventLogger:
    """Records structured, redacted security events."""

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled
        self._events: list[SecurityAuditEvent] = []

    @staticmethod
    def hash_prefix(text: str | None) -> str | None:
        if not text:
            return None
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def record(self, event: SecurityAuditEvent) -> None:
        if not self._enabled:
            return
        self._events.append(event)
        logger.info(
            "llm_security_event request_id=%s stage=%s action=%s severity=%s category=%s risk=%.3f reason=%s rules=%s",
            event.request_id,
            event.stage,
            event.action.value,
            event.severity.value,
            event.category.value,
            event.risk_score,
            event.reason_code,
            ",".join(event.rule_ids),
        )

    @property
    def events(self) -> tuple[SecurityAuditEvent, ...]:
        return tuple(self._events)

    def clear(self) -> None:
        self._events.clear()
