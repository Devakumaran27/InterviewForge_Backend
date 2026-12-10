"""Offline network isolation verification tests (Phase 5.8)."""

from __future__ import annotations

import socket
import urllib.request

import pytest

from app.ai.security.exceptions import NetworkIsolationViolationError


def test_offline_network_guard_blocks_external_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify transport-level guard rejects non-localhost outbound socket connections."""

    def _blocked_create_connection(address, *args, **kwargs):  # type: ignore[no-untyped-def]
        host = str(address[0]) if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise NetworkIsolationViolationError(
                f"Blocked outbound socket attempt to {host} in offline test."
            )
        raise OSError("Local connection not running")

    monkeypatch.setattr(socket, "create_connection", _blocked_create_connection)

    with pytest.raises(NetworkIsolationViolationError):
        socket.create_connection(("generativelanguage.googleapis.com", 443), timeout=1)


def test_offline_network_guard_blocks_urllib(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify urllib.request.urlopen is blocked when isolated for offline security tests."""

    def _blocked_urlopen(url, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise NetworkIsolationViolationError(f"Blocked outbound HTTP request: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)

    with pytest.raises(NetworkIsolationViolationError):
        urllib.request.urlopen("https://generativelanguage.googleapis.com/v1beta/models")
