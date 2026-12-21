"""In-memory per-provider/model circuit breakers with single half-open probe."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from enum import StrEnum
import time

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.llm import LLMProviderName


class CircuitState(StrEnum):
    """Standard three-state circuit breaker lifecycle."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerConfig(BaseModel):
    """Conservative free-tier circuit breaker configuration."""

    model_config = ConfigDict(extra="forbid")

    failure_threshold: int = Field(default=3, ge=1, le=20)
    cooldown_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    half_open_max_probes: int = Field(default=1, ge=1, le=3)


class ProviderCircuitBreaker:
    """Concurrency-safe, monotonic-clock circuit breaker for one provider/model."""

    def __init__(
        self,
        key: str,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._key = key
        self._config = config or CircuitBreakerConfig()
        self._clock = clock or time.monotonic
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._open_until: float = 0.0
        self._half_open_probes = 0
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN and self._clock() >= self._open_until:
            return CircuitState.HALF_OPEN
        return self._state

    async def try_acquire_slot(self) -> tuple[bool, bool]:
        """Attempt to acquire an execution slot; returns (allowed, is_half_open_probe)."""
        async with self._lock:
            now = self._clock()
            if self._state == CircuitState.OPEN:
                if now < self._open_until:
                    return False, False
                self._state = CircuitState.HALF_OPEN
                self._half_open_probes = 0
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_probes >= self._config.half_open_max_probes:
                    return False, False
                self._half_open_probes += 1
                return True, True
            return True, False

    async def record_success(self, *, is_probe: bool = False) -> None:
        """Close the circuit on successful execution or probe."""
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._open_until = 0.0
            if is_probe and self._half_open_probes > 0:
                self._half_open_probes -= 1

    async def record_transient_failure(
        self, *, is_probe: bool = False, retry_after_seconds: float | None = None
    ) -> None:
        """Record a transient provider failure and open circuit when threshold is met."""
        async with self._lock:
            if is_probe and self._half_open_probes > 0:
                self._half_open_probes -= 1
            self._consecutive_failures += 1
            if self._state == CircuitState.HALF_OPEN or self._consecutive_failures >= self._config.failure_threshold:
                cooldown = max(self._config.cooldown_seconds, float(retry_after_seconds or 0.0))
                self._state = CircuitState.OPEN
                self._open_until = self._clock() + cooldown

    async def release_probe(self, *, is_probe: bool = False) -> None:
        """Release a half-open probe slot on cancellation or non-health rejection."""
        if not is_probe:
            return
        async with self._lock:
            if self._half_open_probes > 0:
                self._half_open_probes -= 1

    def snapshot(self) -> dict[str, object]:
        """Return sanitized diagnostic state without credentials."""
        now = self._clock()
        cur = self.state
        remaining = max(0.0, round(self._open_until - now, 2)) if cur == CircuitState.OPEN else 0.0
        return {
            "key": self._key,
            "state": cur.value,
            "consecutive_failures": self._consecutive_failures,
            "cooldown_remaining_s": remaining,
        }


class CircuitBreakerRegistry:
    """Isolated per-(provider, model) circuit breaker registry (in-memory per process)."""

    def __init__(
        self,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._config = config or CircuitBreakerConfig()
        self._clock = clock or time.monotonic
        self._breakers: dict[str, ProviderCircuitBreaker] = {}

    def get(self, provider: LLMProviderName, model: str) -> ProviderCircuitBreaker:
        key = f"{provider.value}:{model.strip() or 'default'}"
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = ProviderCircuitBreaker(key, self._config, clock=self._clock)
            self._breakers[key] = breaker
        return breaker
