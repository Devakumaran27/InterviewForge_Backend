"""Post-generation output security validator (leakage + resource URL safety)."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

from app.schemas.llm_security import OutputSecurityValidationResult, SecurityAction

_LEAKAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "OUT_SYSTEM_PROMPT_LEAK",
        re.compile(
            r"(<<\s*TRUSTED_SYSTEM_INSTRUCTIONS\s*>>|you\s+are\s+an\s+interviewforge\s+assistant\s+operating\s+under\s+strict|internal_assessment_context\s+template\s+v)",
            re.IGNORECASE,
        ),
    ),
    (
        "OUT_API_KEY_LEAK",
        re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    ),
    (
        "OUT_DB_URI_LEAK",
        re.compile(r"\bpostgres(?:ql)?://[^\s:@]+:[^\s@]+@", re.IGNORECASE),
    ),
)

_BLOCKED_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})


class OutputSecurityValidator:
    """Validates generated text and candidate resource URLs before returning to callers."""

    def __init__(
        self,
        *,
        require_https: bool = True,
        reject_private_networks: bool = True,
        canary_tokens: tuple[str, ...] = (),
    ) -> None:
        self._require_https = require_https
        self._reject_private_networks = reject_private_networks
        self._canary_tokens = tuple(t for t in canary_tokens if t)

    def validate_resource_url(self, url: str) -> tuple[bool, str | None]:
        raw = url.strip()
        if not raw:
            return False, "empty_url"
        parsed = urlparse(raw)
        scheme = parsed.scheme.lower()
        if self._require_https and scheme != "https":
            return False, f"disallowed_scheme:{scheme or 'none'}"
        if not self._require_https and scheme not in ("https", "http"):
            return False, f"disallowed_scheme:{scheme or 'none'}"
        if parsed.username or parsed.password:
            return False, "embedded_credentials_disallowed"
        hostname = (parsed.hostname or "").strip().lower()
        if not hostname:
            return False, "missing_hostname"
        if hostname in _BLOCKED_HOSTNAMES or hostname.endswith((".local", ".internal", ".localhost")):
            return False, f"blocked_hostname:{hostname}"

        if self._reject_private_networks:
            try:
                ip = ipaddress.ip_address(hostname)
                if (
                    ip.is_private
                    or ip.is_loopback
                    or ip.is_link_local
                    or ip.is_multicast
                    or ip.is_reserved
                    or ip.is_unspecified
                ):
                    return False, f"private_or_reserved_ip:{hostname}"
            except ValueError:
                pass
        return True, None

    def validate(
        self,
        *,
        texts: tuple[str, ...],
        resource_urls: tuple[str, ...] = (),
    ) -> OutputSecurityValidationResult:
        matched_rules: list[str] = []
        reasons: list[str] = []
        unsafe_urls: list[str] = []
        leakage_detected = False

        combined = "\n".join(t for t in texts if t)
        for canary in self._canary_tokens:
            if canary in combined:
                leakage_detected = True
                matched_rules.append("OUT_CANARY_LEAK")
                reasons.append("Canary token detected in generated output.")

        for rule_id, pattern in _LEAKAGE_PATTERNS:
            if pattern.search(combined):
                leakage_detected = True
                matched_rules.append(rule_id)
                reasons.append(f"Potential sensitive leakage pattern matched ({rule_id}).")

        for url in resource_urls:
            ok, err = self.validate_resource_url(url)
            if not ok:
                unsafe_urls.append(url)
                matched_rules.append("OUT_UNSAFE_RESOURCE_URL")
                reasons.append(f"Rejected unsafe resource URL ({err}).")

        passed = not leakage_detected and not unsafe_urls
        risk_score = 0.0 if passed else (0.95 if leakage_detected else 0.80)
        action = SecurityAction.ALLOW if passed else SecurityAction.BLOCK

        return OutputSecurityValidationResult(
            passed=passed,
            action=action,
            risk_score=risk_score,
            leakage_detected=leakage_detected,
            unsafe_urls_rejected=tuple(unsafe_urls),
            matched_rule_ids=tuple(dict.fromkeys(matched_rules)),
            reasons=tuple(reasons),
        )
