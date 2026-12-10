import asyncio
import logging
import math
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.ai.rag.embeddings.models import (
    AuthenticationError,
    DailyQuotaExhaustedError,
    InvalidRequestError,
    RateLimitError,
    TransientServerError,
)
from app.ai.rag.token_counter import TokenCounter
from app.config import Settings, get_settings
from app.schemas.chunk import ChunkRecord
from app.schemas.embedding import (
    EmbeddingRecord,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingTaskType,
    validate_embedding_vector,
)

logger = logging.getLogger(__name__)

GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_MAX_INPUT_TOKENS = 2048


class EmbeddingProvider(Protocol):
    """Provider-agnostic asynchronous embedding interface."""

    provider_name: str
    model_name: str
    dimensions: int

    async def embed_document(self, text: str) -> EmbeddingResponse:
        """Generate an embedding vector for a retrieval document."""

    async def embed_documents(self, texts: list[str]) -> list[EmbeddingResponse]:
        """Generate embedding vectors for a batch of retrieval documents."""

    async def embed_query(self, text: str) -> EmbeddingResponse:
        """Generate an embedding vector for a retrieval query."""


def l2_normalize(vector: list[float]) -> list[float]:
    """Return L2-normalized unit vector (required for truncated Gemini dimensions)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0 or not math.isfinite(norm):
        raise InvalidRequestError("Cannot normalize zero or non-finite embedding vector.")
    return [v / norm for v in vector]


class GeminiEmbeddingService:
    """Asynchronous Google GenAI embedding service for gemini-embedding-001 (768-dim)."""

    provider_name: str = "gemini"

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
        token_counter: TokenCounter | None = None,
        dispatch_guard: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.embedding_model
        self.dimensions = self.settings.embedding_dimensions
        self.timeout_seconds = self.settings.embedding_timeout_seconds
        self.token_counter = token_counter or TokenCounter()
        self._client = client
        self._dispatch_guard = dispatch_guard

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            api_key = self.settings.require_gemini_api_key()
        except ValueError as exc:
            raise AuthenticationError(str(exc), status_code=401) from exc

        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        return self._client

    async def _embed(self, text: str, task_type: EmbeddingTaskType) -> EmbeddingResponse:
        try:
            req = EmbeddingRequest(
                text=text,
                task_type=task_type,
                dimensions=self.dimensions,
            )
        except Exception as exc:  # noqa: BLE001
            raise InvalidRequestError(f"Invalid embedding request: {exc}") from exc

        estimated_tokens = self.token_counter.count_tokens(req.text)
        if estimated_tokens > GEMINI_MAX_INPUT_TOKENS:
            raise InvalidRequestError(
                f"Input estimated at {estimated_tokens} tokens exceeds {GEMINI_MAX_INPUT_TOKENS} token limit; refusing silent truncation."
            )

        if self._dispatch_guard is not None:
            self._dispatch_guard(self.model_name)

        client = self._get_client()
        config = types.EmbedContentConfig(
            task_type=req.task_type,
            output_dimensionality=req.dimensions,
        )

        try:
            response = await asyncio.wait_for(
                client.aio.models.embed_content(
                    model=self.model_name,
                    contents=req.text,
                    config=config,
                ),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            logger.warning("Gemini embedding request timed out after %.1fs.", self.timeout_seconds)
            raise TransientServerError("Embedding request timed out.", status_code=504) from exc
        except genai_errors.APIError as exc:
            raise self._classify_api_error(exc) from exc
        except OSError as exc:
            raise TransientServerError("Network error while calling Gemini embedding API.") from exc

        embeddings = getattr(response, "embeddings", None)
        if not embeddings or not getattr(embeddings[0], "values", None):
            raise InvalidRequestError("Provider returned an empty embedding response.")

        raw_vector = list(embeddings[0].values)
        try:
            validate_embedding_vector(raw_vector, req.dimensions)
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc

        normalized_vector = l2_normalize(raw_vector)
        return EmbeddingResponse(
            embedding=normalized_vector,
            embedding_provider="gemini",
            embedding_model=self.model_name,
            embedding_dimensions=req.dimensions,
            task_type=req.task_type,
            token_count=max(1, estimated_tokens),
            token_count_method=self.token_counter.method_name,
            is_normalized=True,
        )

    @staticmethod
    def _classify_api_error(exc: genai_errors.APIError) -> Exception:
        status = getattr(exc, "code", None)
        msg_lower = str(exc).lower()
        if status in (401, 403):
            return AuthenticationError("Gemini API authentication failed.", status_code=status)
        if status == 429:
            if any(term in msg_lower for term in ("daily", "per day", "billing", "rpd")):
                return DailyQuotaExhaustedError("Gemini API daily quota or billing limit reached.", status_code=status)
            retry_after = None
            response_obj = getattr(exc, "response", None)
            headers = getattr(response_obj, "headers", None)
            if headers and "retry-after" in headers:
                try:
                    retry_after = float(headers["retry-after"])
                except (TypeError, ValueError):
                    retry_after = None
            return RateLimitError(
                "Gemini API rate limit exceeded.",
                status_code=status,
                retry_after_seconds=retry_after,
            )
        if status in (500, 502, 503, 504):
            return TransientServerError("Gemini embedding service temporarily unavailable.", status_code=status)
        return InvalidRequestError(
            f"Gemini API rejected embedding request (status={status}).",
            status_code=status,
        )

    async def embed_document(self, text: str) -> EmbeddingResponse:
        """Generate L2-normalized RETRIEVAL_DOCUMENT embedding."""
        return await self._embed(text, "RETRIEVAL_DOCUMENT")

    async def embed_documents(self, texts: list[str]) -> list[EmbeddingResponse]:
        """Generate L2-normalized RETRIEVAL_DOCUMENT embeddings for a batch of texts."""
        if not texts:
            return []

        cleaned_texts: list[str] = []
        token_counts: list[int] = []
        for idx, text in enumerate(texts):
            try:
                req = EmbeddingRequest(
                    text=text,
                    task_type="RETRIEVAL_DOCUMENT",
                    dimensions=self.dimensions,
                )
            except Exception as exc:  # noqa: BLE001
                raise InvalidRequestError(f"Invalid batch item[{idx}]: {exc}") from exc

            est = self.token_counter.count_tokens(req.text)
            if est > GEMINI_MAX_INPUT_TOKENS:
                raise InvalidRequestError(
                    f"Batch item[{idx}] estimated at {est} tokens exceeds {GEMINI_MAX_INPUT_TOKENS} limit."
                )
            cleaned_texts.append(req.text)
            token_counts.append(max(1, est))

        if self._dispatch_guard is not None:
            self._dispatch_guard(self.model_name)

        client = self._get_client()
        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=self.dimensions,
        )

        try:
            response = await asyncio.wait_for(
                client.aio.models.embed_content(
                    model=self.model_name,
                    contents=cleaned_texts,
                    config=config,
                ),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            logger.warning("Gemini batch embedding request timed out after %.1fs.", self.timeout_seconds)
            raise TransientServerError("Batch embedding request timed out.", status_code=504) from exc
        except genai_errors.APIError as exc:
            raise self._classify_api_error(exc) from exc
        except OSError as exc:
            raise TransientServerError("Network error while calling Gemini batch embedding API.") from exc

        embeddings = getattr(response, "embeddings", None)
        if not embeddings or len(embeddings) != len(cleaned_texts):
            actual = len(embeddings) if embeddings else 0
            raise InvalidRequestError(
                f"Batch response count mismatch: expected {len(cleaned_texts)}, got {actual}."
            )

        results: list[EmbeddingResponse] = []
        for idx, emb_obj in enumerate(embeddings):
            raw_vector = list(getattr(emb_obj, "values", []) or [])
            try:
                validate_embedding_vector(raw_vector, self.dimensions)
            except ValueError as exc:
                raise InvalidRequestError(f"Invalid vector at batch index {idx}: {exc}") from exc

            normalized_vector = l2_normalize(raw_vector)
            results.append(
                EmbeddingResponse(
                    embedding=normalized_vector,
                    embedding_provider="gemini",
                    embedding_model=self.model_name,
                    embedding_dimensions=self.dimensions,
                    task_type="RETRIEVAL_DOCUMENT",
                    token_count=token_counts[idx],
                    token_count_method=self.token_counter.method_name,
                    is_normalized=True,
                )
            )
        return results

    async def embed_query(self, text: str) -> EmbeddingResponse:
        """Generate L2-normalized RETRIEVAL_QUERY embedding."""
        return await self._embed(text, "RETRIEVAL_QUERY")


async def embed_chunk_record(
    provider: EmbeddingProvider,
    chunk: dict[str, Any] | ChunkRecord,
) -> EmbeddingRecord:
    """Embed strictly chunk.embedding_text (never full chunk.content) and return EmbeddingRecord."""
    parsed = chunk if isinstance(chunk, ChunkRecord) else ChunkRecord.model_validate(chunk)
    response = await provider.embed_document(parsed.embedding_text)
    return EmbeddingRecord(
        chunk_id=parsed.chunk_id,
        document_id=parsed.document_id,
        source_record_id=parsed.source_record_id,
        embedding_text_hash=parsed.embedding_text_hash,
        embedding=response.embedding,
        embedding_provider=response.embedding_provider,
        embedding_model=response.embedding_model,
        embedding_dimensions=response.embedding_dimensions,
        task_type=response.task_type,
        token_count=response.token_count,
        token_count_method=response.token_count_method,
        review_status=parsed.review_status,
        visibility=parsed.visibility,
    )
