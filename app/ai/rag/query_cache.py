import asyncio
import hashlib
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class QueryCacheIdentity:
    """Mode- and config-aware cache key components for query vectors."""

    execution_mode: str
    provider: str
    model: str
    dimensions: int
    task_type: str
    normalization_strategy: str
    schema_version: str
    query_text_hash: str

    def to_key(self) -> str:
        raw = "|".join(
            [
                self.execution_mode,
                self.provider,
                self.model,
                str(self.dimensions),
                self.task_type,
                self.normalization_strategy,
                self.schema_version,
                self.query_text_hash,
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class _CacheEntry:
    vector: list[float]
    expires_at: float


class QueryEmbeddingCache:
    """Bounded in-memory LRU+TTL cache with concurrent duplicate-query coalescing."""

    def __init__(
        self,
        max_entries: int = 256,
        ttl_seconds: int = 3600,
        monotonic_clock: Callable[[], float] | None = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1.")
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be >= 1.")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._monotonic = monotonic_clock or time.monotonic
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._in_flight: dict[str, asyncio.Future[list[float]]] = {}
        self._lock = asyncio.Lock()

    async def get(self, identity: QueryCacheIdentity) -> list[float] | None:
        """Return a copy of a valid non-expired cached vector, or None."""
        key = identity.to_key()
        now = self._monotonic()
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if now >= entry.expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return list(entry.vector)

    async def put(self, identity: QueryCacheIdentity, vector: list[float]) -> None:
        """Store a vector copy under LRU+TTL bounds."""
        key = identity.to_key()
        now = self._monotonic()
        async with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = _CacheEntry(
                vector=list(vector),
                expires_at=now + self.ttl_seconds,
            )
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    async def get_or_compute(
        self,
        identity: QueryCacheIdentity,
        compute_fn: Callable[[], Awaitable[list[float]]],
    ) -> tuple[list[float], bool]:
        """Return (vector, cache_hit) with single-flight protection for concurrent identical queries."""
        key = identity.to_key()
        now = self._monotonic()
        leader = False
        fut: asyncio.Future[list[float]] | None = None

        async with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if now < entry.expires_at:
                    self._entries.move_to_end(key)
                    return list(entry.vector), True
                del self._entries[key]

            existing_fut = self._in_flight.get(key)
            if existing_fut is not None:
                fut = existing_fut
            else:
                loop = asyncio.get_running_loop()
                fut = loop.create_future()
                self._in_flight[key] = fut
                leader = True

        if not leader:
            assert fut is not None
            vec = await asyncio.shield(fut)
            return list(vec), True

        assert fut is not None
        try:
            vec = await compute_fn()
            await self.put(identity, vec)
            if not fut.done():
                fut.set_result(list(vec))
            return list(vec), False
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
                fut.exception()
            raise
        finally:
            async with self._lock:
                self._in_flight.pop(key, None)

    def size(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
