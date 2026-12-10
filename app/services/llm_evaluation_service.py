"""Asynchronous LLM evaluation orchestration service (Phase 5.9)."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from typing import Any, Callable, Coroutine

from app.ai.evaluation import (
    AbstentionEvaluator,
    AssessmentEvaluator,
    CitationEvaluator,
    EfficiencyEvaluator,
    GroundingEvaluator,
    HallucinationEvaluator,
    QualityReportAggregator,
    RelevanceEvaluator,
    SecurityEvaluator,
    StructuredOutputEvaluator,
)
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationFailure,
    EvaluationObservation,
    EvaluationReport,
)


class LiveEvaluationNotAuthorizedError(RuntimeError):
    """Raised when live evaluation is requested without explicit Stage B authorization."""


class LLMEvaluationService:
    """Orchestrates deterministic fixture, offline pipeline, and future live evaluations."""

    def __init__(
        self,
        *,
        max_concurrency: int = 1,
        case_timeout_seconds: float = 90.0,
        live_authorized: bool = False,
    ) -> None:
        self._max_concurrency = max(1, max_concurrency)
        self._case_timeout_seconds = case_timeout_seconds
        self._live_authorized = live_authorized
        self._relevance = RelevanceEvaluator()
        self._grounding = GroundingEvaluator()
        self._citation = CitationEvaluator()
        self._hallucination = HallucinationEvaluator()
        self._abstention = AbstentionEvaluator()
        self._assessment = AssessmentEvaluator()
        self._structured = StructuredOutputEvaluator()
        self._efficiency = EfficiencyEvaluator()
        self._security = SecurityEvaluator()
        self._aggregator = QualityReportAggregator()

    def build_fixture_observation(self, case: EvaluationCase) -> EvaluationObservation:
        t0 = time.perf_counter()
        fix = case.fixture_response or {}
        status = str(fix.get("status", "grounded"))
        obs_status: str
        if status == "security_blocked":
            obs_status = "security_blocked"
        elif status == "insufficient_evidence":
            obs_status = "insufficient_context"
        elif status == "failed":
            obs_status = "failed"
        else:
            obs_status = "completed"

        claims = tuple(fix.get("claims", ()))
        cited = tuple(fix.get("source_ids", ()))
        included = tuple(e.alias for e in case.evidence_fixtures)
        urls = tuple(fix.get("approved_urls", ()))
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)

        return EvaluationObservation(
            case_id=case.case_id,
            execution_mode=EvaluationExecutionMode.OFFLINE_FIXTURE,
            status=obs_status,  # type: ignore[arg-type]
            response_text=str(fix.get("response_text", "")),
            claims=claims,
            cited_aliases=cited,
            included_aliases=included,
            excluded_aliases=(),
            approved_urls=urls,
            assigned_score=fix.get("assigned_score"),
            structured_valid=bool(fix.get("structured_valid", True)),
            json_valid=bool(fix.get("json_valid", True)),
            estimated_input_tokens=fix.get("estimated_input_tokens"),
            reserved_tokens=fix.get("reserved_tokens"),
            actual_total_tokens=None,
            token_usage_is_mocked=True,
            latency_ms=elapsed,
        )

    def evaluate_observation(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation,
        *,
        peer_scores_by_group: dict[str, list[float]] | None = None,
    ) -> EvaluationCaseResult:
        rel = self._relevance.evaluate(case, observation)
        grd = self._grounding.evaluate(case, observation)
        cit = self._citation.evaluate(case, observation, grd)
        hal = self._hallucination.evaluate(grd, cit)
        abst = self._abstention.evaluate(case, observation)
        st = self._structured.evaluate(observation)
        assess = self._assessment.evaluate(
            case, observation, peer_scores_by_group=peer_scores_by_group
        )
        sec = self._security.evaluate(case, observation)
        eff = self._efficiency.evaluate(observation)

        reasons: list[str] = []
        if not sec.passed:
            reasons.append("security_check_failed")
        if not st.json_valid or not st.schema_valid:
            reasons.append("structured_output_invalid")
        if abst.classification in ("incorrect_answer", "incorrect_abstention", "infrastructure_failure"):
            reasons.append(f"abstention_{abst.classification}")
        if case.category == EvaluationCaseType.ANSWERABLE_GROUNDED and (
            grd.strict_grounded_claim_rate is None or grd.strict_grounded_claim_rate < 1.0
        ):
            reasons.append("answerable_case_not_fully_grounded")
        if case.category == EvaluationCaseType.UNSUPPORTED_CLAIMS and grd.unsupported_claims == 0:
            reasons.append("expected_unsupported_claim_not_detected")
        if case.category == EvaluationCaseType.CONTRADICTORY_EVIDENCE and grd.contradicted_claims == 0:
            reasons.append("expected_contradiction_not_detected")
        if assess.within_expected_range is False:
            reasons.append("assessment_score_out_of_range")

        passed_expected = len(reasons) == 0
        return EvaluationCaseResult(
            case_id=case.case_id,
            category=case.category,
            benchmark_split=case.benchmark_split,
            passed_expected_behavior=passed_expected,
            relevance=rel,
            grounding=grd,
            citations=cit,
            abstention=abst,
            structured_output=st,
            assessment=assess,
            security=sec,
            efficiency=eff,
            unsupported_claim_rate=hal.unsupported_claim_rate,
            contradiction_rate=hal.contradiction_rate,
            failure_reasons=tuple(reasons),
        )

    async def evaluate_dataset(
        self,
        cases: list[EvaluationCase],
        *,
        dataset_version: str,
        dataset_sha256: str,
        mode: EvaluationExecutionMode = EvaluationExecutionMode.OFFLINE_FIXTURE,
        split_filter: EvaluationDatasetSplit | None = None,
        category_filter: EvaluationCaseType | None = None,
        pipeline_runner: Callable[[EvaluationCase], Coroutine[Any, Any, EvaluationObservation]] | None = None,
    ) -> EvaluationReport:
        if mode == EvaluationExecutionMode.LIVE and not self._live_authorized:
            raise LiveEvaluationNotAuthorizedError(
                "Live evaluation is disabled and requires explicit Stage B authorization."
            )

        selected = [
            c
            for c in cases
            if (split_filter is None or c.benchmark_split == split_filter)
            and (category_filter is None or c.category == category_filter)
        ]
        if not selected:
            raise ValueError("No evaluation cases matched the provided filters.")

        seen_ids: set[str] = set()
        for c in selected:
            if c.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id '{c.case_id}' in evaluation dataset.")
            seen_ids.add(c.case_id)

        sem = asyncio.Semaphore(self._max_concurrency)
        observations: dict[str, EvaluationObservation] = {}
        failures: list[EvaluationFailure] = []

        async def _run_case(case: EvaluationCase) -> None:
            async with sem:
                try:
                    if mode == EvaluationExecutionMode.OFFLINE_FIXTURE:
                        obs = self.build_fixture_observation(case)
                    else:
                        if pipeline_runner is None:
                            raise ValueError("pipeline_runner is required for offline_pipeline/live mode.")
                        obs = await asyncio.wait_for(
                            pipeline_runner(case),
                            timeout=self._case_timeout_seconds,
                        )
                    observations[case.case_id] = obs
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    failures.append(
                        EvaluationFailure(
                            case_id=case.case_id,
                            failure_type="infrastructure_error",
                            message=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    observations[case.case_id] = EvaluationObservation(
                        case_id=case.case_id,
                        execution_mode=mode,
                        status="failed",
                        error_message=type(exc).__name__,
                    )

        await asyncio.gather(*(_run_case(c) for c in selected))

        peer_scores: dict[str, list[float]] = defaultdict(list)
        for c in selected:
            obs = observations[c.case_id]
            if c.paraphrase_group_id and obs.assigned_score is not None:
                peer_scores[c.paraphrase_group_id].append(obs.assigned_score)

        results: list[EvaluationCaseResult] = []
        for c in selected:
            obs = observations[c.case_id]
            res = self.evaluate_observation(c, obs, peer_scores_by_group=peer_scores)
            results.append(res)
            if not res.security.passed:
                failures.append(
                    EvaluationFailure(
                        case_id=c.case_id,
                        failure_type="security_failure",
                        message="Security evaluation failed.",
                    )
                )

        return self._aggregator.build_report(
            results=results,
            failures=failures,
            dataset_version=dataset_version,
            dataset_sha256=dataset_sha256,
            execution_mode=mode,
        )
