"""Trusted source registry mapping server-assigned aliases (S1..Sk) to retrieval sources."""

from __future__ import annotations

from app.ai.rag.generation.exceptions import RAGContextValidationError
from app.schemas.rag_generation import GroundingSource


class GroundingSourceRegistry:
    """Maintains immutable request-local S1..Sk aliases for context blocks."""

    def __init__(self, *, request_id: str | None = None) -> None:
        self.request_id = request_id
        self._by_alias: dict[str, GroundingSource] = {}
        self._by_record_id: dict[str, GroundingSource] = {}
        self._initial_aliases: list[str] = []
        self._dropped_aliases: set[str] = set()
        self._restricted_aliases: set[str] = set()
        self._excluded_aliases: set[str] = set()

    def register_initial_alias(self, alias: str) -> None:
        if alias not in self._initial_aliases:
            self._initial_aliases.append(alias)

    def register_included(self, source: GroundingSource) -> None:
        if source.alias in self._by_alias:
            raise RAGContextValidationError(
                f"Duplicate source alias '{source.alias}' in GroundingSourceRegistry."
            )
        if source.source_record_id in self._by_record_id:
            raise RAGContextValidationError(
                f"Duplicate source_record_id '{source.source_record_id}' in GroundingSourceRegistry."
            )
        if source.alias in self._excluded_aliases or source.alias in self._restricted_aliases:
            raise RAGContextValidationError(
                f"Alias '{source.alias}' was excluded or restricted and cannot be included."
            )
        self.register_initial_alias(source.alias)
        self._by_alias[source.alias] = source
        self._by_record_id[source.source_record_id] = source

    def mark_dropped_alias(self, alias: str) -> None:
        self.register_initial_alias(alias)
        self._dropped_aliases.add(alias)

    def mark_restricted_alias(self, alias: str) -> None:
        self.register_initial_alias(alias)
        self._restricted_aliases.add(alias)

    def mark_excluded_alias(self, alias: str) -> None:
        self.register_initial_alias(alias)
        self._excluded_aliases.add(alias)

    def get(self, alias: str) -> GroundingSource | None:
        return self._by_alias.get(alias)

    def is_included(self, alias: str) -> bool:
        return alias in self._by_alias

    def is_dropped(self, alias: str) -> bool:
        return alias in self._dropped_aliases

    def is_restricted(self, alias: str) -> bool:
        return alias in self._restricted_aliases

    def is_excluded(self, alias: str) -> bool:
        return alias in self._excluded_aliases

    def initial_aliases(self) -> tuple[str, ...]:
        return tuple(self._initial_aliases)

    def excluded_aliases(self) -> tuple[str, ...]:
        return tuple(sorted(self._excluded_aliases))

    def all_included(self) -> tuple[GroundingSource, ...]:
        return tuple(self._by_alias.values())
