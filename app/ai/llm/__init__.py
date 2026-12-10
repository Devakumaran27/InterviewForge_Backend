"""Provider-independent LLM abstraction package."""

from app.ai.llm.base import BaseLLMProvider
from app.ai.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMContentFilteredError,
    LLMDailyQuotaExhaustedError,
    LLMDuplicateJSONKeyError,
    LLMEmptyResponseError,
    LLMInvalidJSONError,
    LLMLiveDisabledError,
    LLMModelNotFoundError,
    LLMPermissionError,
    LLMProviderNotImplementedError,
    LLMPydanticValidationError,
    LLMQuotaWaitExceededError,
    LLMRateLimitError,
    LLMRequestBudgetExhaustedError,
    LLMResponseSizeExceededError,
    LLMResponseValidationError,
    LLMSchemaUnsupportedError,
    LLMServiceError,
    LLMTimeoutError,
    LLMTokenBudgetExceededError,
    LLMTransientError,
    LLMTruncatedResponseError,
    LLMUnsupportedProviderError,
    LLMUsageLedgerError,
    sanitize_llm_error_message,
)
from app.ai.llm.execution_guard import LiveExecutionGuard
from app.ai.llm.factory import LLMProviderFactory, OfflineMockLLMProvider
from app.ai.llm.providers import GeminiLLMProvider
from app.ai.llm.quota_manager import GenerationQuotaManager
from app.ai.llm.retry_manager import (
    RequestBudgetController,
    RetryManager,
    parse_retry_after_header,
)
from app.ai.llm.schema_adapter import AdaptedGeminiSchema, GeminiSchemaAdapter
from app.ai.llm.structured_output import StructuredOutputParser
from app.ai.llm.token_budget import TokenBudgetManager
from app.ai.llm.usage_ledger import GenerationUsageLedger

__all__ = [
    "AdaptedGeminiSchema",
    "BaseLLMProvider",
    "GeminiLLMProvider",
    "GeminiSchemaAdapter",
    "GenerationQuotaManager",
    "GenerationUsageLedger",
    "LLMAuthenticationError",
    "LLMConfigurationError",
    "LLMContentFilteredError",
    "LLMDailyQuotaExhaustedError",
    "LLMDuplicateJSONKeyError",
    "LLMEmptyResponseError",
    "LLMInvalidJSONError",
    "LLMLiveDisabledError",
    "LLMModelNotFoundError",
    "LLMPermissionError",
    "LLMProviderFactory",
    "LLMProviderNotImplementedError",
    "LLMPydanticValidationError",
    "LLMQuotaWaitExceededError",
    "LLMRateLimitError",
    "LLMRequestBudgetExhaustedError",
    "LLMResponseSizeExceededError",
    "LLMResponseValidationError",
    "LLMSchemaUnsupportedError",
    "LLMServiceError",
    "LLMTimeoutError",
    "LLMTokenBudgetExceededError",
    "LLMTransientError",
    "LLMTruncatedResponseError",
    "LLMUnsupportedProviderError",
    "LLMUsageLedgerError",
    "LiveExecutionGuard",
    "OfflineMockLLMProvider",
    "RequestBudgetController",
    "RetryManager",
    "StructuredOutputParser",
    "TokenBudgetManager",
    "parse_retry_after_header",
    "sanitize_llm_error_message",
]
