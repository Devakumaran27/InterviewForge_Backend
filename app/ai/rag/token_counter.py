import math
import re
import unicodedata
from typing import Any, Protocol


class TokenizerAdapter(Protocol):
    """Protocol for pluggable exact or heuristic tokenizers (Phase 4.3 extension point)."""

    method_name: str
    is_exact_api_count: bool

    def count_tokens(self, text: str) -> int:
        """Return token count for the given text."""


class TokenCounter:
    """Offline deterministic heuristic token estimator supporting Unicode, Markdown, and code."""

    method_name: str = "heuristic_subword_bpe_regex_v1"
    is_exact_api_count: bool = False

    def __init__(
        self,
        target_chunk_tokens: int = 512,
        soft_max_chunk_tokens: int = 1024,
    ) -> None:
        if target_chunk_tokens <= 0 or soft_max_chunk_tokens < target_chunk_tokens:
            raise ValueError("Invalid provisional token limits.")
        self.target_chunk_tokens = target_chunk_tokens
        self.soft_max_chunk_tokens = soft_max_chunk_tokens

    def count_tokens(self, text: str) -> int:
        """Estimate token count locally without calling external APIs."""
        if not text or not text.strip():
            return 0

        normalized = unicodedata.normalize("NFKC", text)
        tokens = re.findall(r"[^\W_]+|[^\w\s]|_", normalized, flags=re.UNICODE)
        total = 0
        for tok in tokens:
            if tok.isalnum():
                total += max(1, math.ceil(len(tok) / 3.8))
            else:
                total += 1
        return int(total)

    def batch_stats(self, texts: list[str]) -> dict[str, Any]:
        """Compute aggregate token estimation statistics for a batch of texts."""
        if not texts:
            return {
                "count": 0,
                "min_tokens": 0,
                "max_tokens": 0,
                "avg_tokens": 0.0,
                "total_tokens": 0,
                "token_count_method": self.method_name,
                "is_exact_api_count": self.is_exact_api_count,
            }

        counts = [self.count_tokens(t) for t in texts]
        total = sum(counts)
        return {
            "count": len(counts),
            "min_tokens": min(counts),
            "max_tokens": max(counts),
            "avg_tokens": round(total / len(counts), 2),
            "total_tokens": total,
            "token_count_method": self.method_name,
            "is_exact_api_count": self.is_exact_api_count,
        }
