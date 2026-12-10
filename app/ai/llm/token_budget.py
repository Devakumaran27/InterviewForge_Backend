"""Heuristic generation token budgeting and usage reconciliation."""

from __future__ import annotations

import json
import math

from pydantic import BaseModel

from app.ai.llm.exceptions import LLMTokenBudgetExceededError
from app.ai.rag.token_counter import TokenCounter
from app.schemas.llm import LLMRequest, LLMStructuredRequest, LLMUsage
from app.schemas.llm_quota import (
    QuotaReservation,
    QuotaReservationStatus,
    TokenBudget,
    UsageReconciliation,
)


class TokenBudgetManager:
    """Computes conservative heuristic token budgets without calling provider APIs."""

    MESSAGE_FRAMING_TOKENS = 4
    REQUEST_OVERHEAD_TOKENS = 8
    ACCOUNTING_POLICY = "conservative_input_plus_max_output"

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        max_input_tokens: int = 16384,
        max_output_tokens: int = 2048,
        context_window_tokens: int | None = None,
        estimation_margin: float = 0.15,
    ) -> None:
        if max_input_tokens < 1 or max_output_tokens < 1:
            raise ValueError("Token budget limits must be positive.")
        if not (0.0 <= estimation_margin < 1.0):
            raise ValueError("estimation_margin must be in [0.0, 1.0).")
        self._token_counter = token_counter or TokenCounter()
        self._max_input_tokens = max_input_tokens
        self._max_output_tokens = max_output_tokens
        self._context_window_tokens = context_window_tokens
        self._estimation_margin = estimation_margin

    def estimate_budget(
        self,
        request: LLMRequest,
        *,
        default_max_output_tokens: int | None = None,
    ) -> TokenBudget:
        """Estimate input/output/reserved tokens and reject oversized requests."""
        sys_tokens = (
            self._token_counter.count_tokens(request.system_instruction)
            if request.system_instruction
            else 0
        )
        msg_tokens = sum(
            self._token_counter.count_tokens(msg.content) + self.MESSAGE_FRAMING_TOKENS
            for msg in request.messages
        )

        schema_tokens = 0
        if isinstance(request, LLMStructuredRequest):
            if isinstance(request.response_schema, type) and issubclass(
                request.response_schema, BaseModel
            ):
                schema_json = json.dumps(
                    request.response_schema.model_json_schema(),
                    sort_keys=True,
                    ensure_ascii=True,
                )
                schema_tokens = self._token_counter.count_tokens(schema_json)
            elif isinstance(request.response_schema, dict):
                schema_json = json.dumps(
                    request.response_schema, sort_keys=True, ensure_ascii=True
                )
                schema_tokens = self._token_counter.count_tokens(schema_json)

        estimated_input = (
            sys_tokens + msg_tokens + schema_tokens + self.REQUEST_OVERHEAD_TOKENS
        )
        requested_output = (
            request.max_output_tokens
            if request.max_output_tokens is not None
            else (default_max_output_tokens or self._max_output_tokens)
        )

        if estimated_input > self._max_input_tokens:
            raise LLMTokenBudgetExceededError(
                f"Estimated input tokens ({estimated_input}) exceed max_input_tokens ({self._max_input_tokens})."
            )
        if requested_output > self._max_output_tokens:
            raise LLMTokenBudgetExceededError(
                f"Requested max_output_tokens ({requested_output}) exceed configured limit ({self._max_output_tokens})."
            )
        if (
            self._context_window_tokens is not None
            and (estimated_input + requested_output) > self._context_window_tokens
        ):
            raise LLMTokenBudgetExceededError(
                f"Combined input+output budget ({estimated_input + requested_output}) exceeds context window ({self._context_window_tokens})."
            )

        margined_input = math.ceil(estimated_input * (1.0 + self._estimation_margin))
        reserved_tokens = margined_input + requested_output

        return TokenBudget(
            estimated_system_tokens=sys_tokens,
            estimated_messages_tokens=msg_tokens,
            estimated_schema_tokens=schema_tokens,
            estimated_overhead_tokens=self.REQUEST_OVERHEAD_TOKENS,
            estimated_input_tokens=estimated_input,
            max_output_tokens=requested_output,
            reserved_tokens=reserved_tokens,
            estimation_margin=self._estimation_margin,
            estimation_method=self._token_counter.method_name,
            accounting_policy=self.ACCOUNTING_POLICY,
            is_exact_api_count=False,
        )

    @staticmethod
    def reconcile_usage(
        reservation: QuotaReservation,
        usage: LLMUsage | None,
        *,
        reached_provider: bool,
    ) -> UsageReconciliation:
        """Reconcile estimated reservation with actual provider-reported LLMUsage.

        Never fabricates missing usage and never double-counts cached/reasoning tokens
        when provider total_tokens is already reported.
        """
        if not reached_provider:
            return UsageReconciliation(
                reservation_id=reservation.reservation_id,
                request_id=reservation.request_id,
                final_status=QuotaReservationStatus.RELEASED,
                reserved_tokens=reservation.estimated_tokens,
                accounted_tokens=0,
                token_delta=-reservation.estimated_tokens,
                request_units_consumed=0,
                usage_reported_by_provider=False,
            )

        if usage is not None:
            reported_total = usage.total_tokens
            if reported_total is None and (
                usage.prompt_tokens is not None or usage.completion_tokens is not None
            ):
                reported_total = (usage.prompt_tokens or 0) + (
                    usage.completion_tokens or 0
                ) + (usage.reasoning_tokens or 0)

            if reported_total is not None:
                return UsageReconciliation(
                    reservation_id=reservation.reservation_id,
                    request_id=reservation.request_id,
                    final_status=QuotaReservationStatus.RECONCILED,
                    reserved_tokens=reservation.estimated_tokens,
                    actual_input_tokens=usage.prompt_tokens,
                    actual_output_tokens=usage.completion_tokens,
                    actual_total_tokens=reported_total,
                    cached_input_tokens=usage.cached_input_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    accounted_tokens=reported_total,
                    token_delta=reported_total - reservation.estimated_tokens,
                    request_units_consumed=reservation.request_units,
                    usage_reported_by_provider=True,
                )

        # Provider may have been reached, but usage metadata is missing: conservative retention.
        return UsageReconciliation(
            reservation_id=reservation.reservation_id,
            request_id=reservation.request_id,
            final_status=QuotaReservationStatus.UNCERTAIN_CONSUMPTION,
            reserved_tokens=reservation.estimated_tokens,
            accounted_tokens=reservation.estimated_tokens,
            token_delta=0,
            request_units_consumed=reservation.request_units,
            usage_reported_by_provider=False,
        )
