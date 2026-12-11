"""Phase 5.9 Stage B Controlled Live RAG Evaluation Runner & Preflight."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import selectors
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ai.evaluation import (
    AbstentionEvaluator,
    CitationEvaluator,
    GroundingEvaluator,
    RelevanceEvaluator,
    SecurityEvaluator,
)
from app.ai.llm.combined_budget import (
    MAX_STAGE_B_COMBINED_ATTEMPTS,
    MAX_STAGE_B_EMBEDDING_ATTEMPTS,
    MAX_STAGE_B_GENERATION_ATTEMPTS,
    LiveRAGAuthorizationPlan,
    PersistedCombinedRequestBudget,
    PersistedConsumedAuthorizationRegistry,
)
from app.ai.llm.execution_guard import LiveExecutionGuard
from app.ai.llm.providers.gemini import GeminiLLMProvider
from app.ai.llm.quota_manager import GenerationQuotaManager
from app.ai.prompts.templates.grounded_generation import register_grounded_generation_templates
from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.ai.rag.token_counter import TokenCounter
from app.config import get_settings
from app.database.connection import close_db_pool, get_db_connection, init_db_pool, read_only_transaction
from app.schemas.llm_evaluation import (
    EvaluationCase,
    EvaluationCaseType,
    EvaluationDatasetSplit,
    EvaluationExecutionMode,
    EvaluationObservation,
    LiveEvaluationPlan,
)
from app.schemas.llm_quota import GenerationQuotaConfiguration, GenerationRequestBudget
from app.schemas.prompt import PromptRenderRequest
from app.schemas.quota import QuotaConfiguration
from app.schemas.rag_generation import (
    CandidateSafeGenerationResult,
    RAGGenerationConfiguration,
    RAGGenerationPurpose,
    RAGGenerationRequest,
    RAGGenerationStatus,
)
from app.services.llm_service import LLMService
from app.services.rag_generation_service import RAGGenerationService
from app.services.retrieval_service import RetrievalService

APPROVED_RECOVERY_DRAFT_FINGERPRINT = "07bcd6f9ccd21278eaef9e7cc277a1a2cf973cf6ed4a7fe6c7d7605575e955ae"
APPROVED_RECOVERY_SCENARIO_FINGERPRINT = "a6e8ed7d328c96f6142e3cf8d2d221ad7bdf51cb61d5adf656bac6a77e4ca299"
MAX_COMBINED_GENERATION_RESERVATION = 15760


def _compute_lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def build_preflight_report() -> dict[str, Any]:
    manifest_path = BACKEND_ROOT / "evaluation" / "stage_b_final_scenario_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan = LiveEvaluationPlan(
        readiness_status="ready_for_user_review",
        max_scenarios=5,
        max_embedding_attempts=MAX_STAGE_B_EMBEDDING_ATTEMPTS,
        max_generation_attempts=MAX_STAGE_B_GENERATION_ATTEMPTS,
        max_combined_attempts=MAX_STAGE_B_COMBINED_ATTEMPTS,
        max_retries=0,
        concurrency=1,
        unconfirmed_quotas=(),
        missing_authorizations=(),
    )
    return {
        "phase": "5.9-Stage-B",
        "preflight_execution_mode": "offline_preflight",
        "readiness_status": plan.readiness_status,
        "external_generation_requests": 0,
        "external_embedding_requests": 0,
        "scenario_fingerprint": manifest["scenario_fingerprint"],
        "proposed_budget": {
            "max_scenarios": plan.max_scenarios,
            "max_embedding_attempts": plan.max_embedding_attempts,
            "max_generation_attempts": plan.max_generation_attempts,
            "max_combined_attempts": plan.max_combined_attempts,
            "max_retries": plan.max_retries,
            "concurrency": plan.concurrency,
        },
        "total_estimated_embedding_tokens": manifest["total_estimated_embedding_tokens"],
        "total_reserved_generation_tokens": manifest["total_reserved_generation_tokens"],
        "proposed_scenarios": manifest["scenarios"],
    }


def validate_live_cli_request(
    *,
    authorization_plan_path: str | None,
    max_embedding_attempts: int,
    max_generation_attempts: int,
    max_combined_attempts: int,
    max_retries: int,
    concurrency: int,
    authorize_live_run: bool,
) -> LiveRAGAuthorizationPlan:
    if not authorize_live_run:
        raise ValueError("--authorize-live-run is required.")
    if max_embedding_attempts > MAX_STAGE_B_EMBEDDING_ATTEMPTS or max_embedding_attempts < 1:
        raise ValueError("max_embedding_attempts must be between 1 and 5.")
    if max_generation_attempts > MAX_STAGE_B_GENERATION_ATTEMPTS or max_generation_attempts < 0:
        raise ValueError("max_generation_attempts must be between 0 and 4.")
    if max_combined_attempts > MAX_STAGE_B_COMBINED_ATTEMPTS or max_combined_attempts < 1:
        raise ValueError("max_combined_attempts must be between 1 and 9.")
    if max_retries != 0:
        raise ValueError("max_retries must be 0.")
    if concurrency != 1:
        raise ValueError("concurrency must be 1.")
    if not authorization_plan_path:
        raise ValueError("--authorization-plan is required.")
    plan_file = Path(authorization_plan_path)
    if not plan_file.exists():
        raise ValueError("Authorization plan file does not exist.")
    plan = LiveRAGAuthorizationPlan.model_validate(json.loads(plan_file.read_text(encoding="utf-8")))
    if not plan.approved:
        raise ValueError("Authorization plan is not marked approved=true.")
    return plan


def _build_approved_plan_from_draft(
    draft_path: Path,
    manifest_path: Path,
    *,
    max_embedding_attempts: int,
    max_generation_attempts: int,
    max_combined_attempts: int,
    max_retries: int,
    concurrency: int,
    authorize_live_run: bool,
) -> tuple[LiveRAGAuthorizationPlan, dict[str, Any], str, str]:
    if not authorize_live_run:
        raise ValueError("--authorize-live-run is required.")
    if max_embedding_attempts > MAX_STAGE_B_EMBEDDING_ATTEMPTS or max_embedding_attempts < 1:
        raise ValueError("max_embedding_attempts must be 1..5.")
    if max_generation_attempts > MAX_STAGE_B_GENERATION_ATTEMPTS or max_generation_attempts < 0:
        raise ValueError("max_generation_attempts must be 0..4.")
    if max_combined_attempts > MAX_STAGE_B_COMBINED_ATTEMPTS or max_combined_attempts < 1:
        raise ValueError("max_combined_attempts must be 1..9.")
    if max_retries != 0:
        raise ValueError("max_retries must be 0.")
    if concurrency != 1:
        raise ValueError("concurrency must be 1.")

    draft_fp = _compute_lf_sha256(draft_path)
    if draft_fp != APPROVED_RECOVERY_DRAFT_FINGERPRINT:
        raise ValueError(f"Recovery draft fingerprint mismatch: {draft_fp}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sc_fp = hashlib.sha256(
        json.dumps(manifest["scenarios"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if sc_fp != APPROVED_RECOVERY_SCENARIO_FINGERPRINT:
        raise ValueError(f"Recovery scenario fingerprint mismatch: {sc_fp}")

    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    exp_str = str(draft["authorization_expiration"]).replace(" (proposed)", "").strip()
    exp_dt = datetime.fromisoformat(exp_str.replace("Z", "+00:00"))
    if exp_dt <= datetime.now(timezone.utc):
        raise ValueError("Authorization has expired.")

    plan = LiveRAGAuthorizationPlan(
        plan_version=draft["plan_version"],
        plan_id=f"stage-b2-exec-{uuid.uuid4().hex[:8]}",
        approved=True,
        approved_scenario_ids=tuple(draft["approved_scenario_ids"]),
        per_scenario_embedding_ceilings={s["scenario_id"]: s["embedding_attempt_ceiling"] for s in manifest["scenarios"]},
        per_scenario_generation_ceilings={s["scenario_id"]: s["generation_attempt_ceiling"] for s in manifest["scenarios"]},
        approved_embedding_model=draft["approved_embedding_model"],
        approved_generation_model=draft["approved_generation_model"],
        approved_prompt_versions=draft["approved_prompt_versions"],
        max_embedding_attempts=max_embedding_attempts,
        max_generation_attempts=max_generation_attempts,
        max_combined_attempts=max_combined_attempts,
        max_retries=0,
        max_concurrency=1,
        embedding_rpm_limit=100,
        embedding_tpm_limit=30000,
        embedding_rpd_limit=1000,
        embedding_tpd_limit_status="confirmed_none",
        generation_rpm_limit=15,
        generation_tpm_limit=250000,
        generation_rpd_limit=500,
        generation_tpd_limit_status="confirmed_none",
        confirmed_provider_day_usage={"embedding_requests": 1, "generation_requests": 4},
        confirmed_free_tier=True,
        confirmed_no_paid_billing=True,
        confirmed_api_key_project="Default Gemini Project",
        confirmed_data_transmission=True,
        approved_scenario_fingerprint=sc_fp,
        authorization_expiration=exp_dt,
    )
    return plan, manifest, draft_fp, sc_fp


def _build_live_rag_services(
    run_id: str,
    live_settings: Any,
    plan: LiveRAGAuthorizationPlan,
    dispatch_state: dict[str, Any],
) -> tuple[Any, Any, Any, Any]:
    """Initialize embedding, LLM, and RAG services with dispatch guards."""
    def _emb_dispatch_guard(model_name: str) -> None:
        rid = dispatch_state["budget"].reserve_attempt(
            plan=plan,
            scenario_id=dispatch_state["current_scenario_id"],
            request_type="embedding",
            model=model_name,
        )
        dispatch_state["active_emb_res"] = rid
        if rid is not None:
            dispatch_state["budget"].transition(rid, "dispatch_started")

    def _gen_dispatch_guard(model_name: str) -> None:
        rid = dispatch_state["budget"].reserve_attempt(
            plan=plan,
            scenario_id=dispatch_state["current_scenario_id"],
            request_type="generation",
            model=model_name,
        )
        dispatch_state["active_gen_res"] = rid
        if rid is not None:
            dispatch_state["budget"].transition(rid, "dispatch_started")

    emb_provider = GeminiEmbeddingService(settings=live_settings, dispatch_guard=_emb_dispatch_guard)
    emb_quota = QuotaManager(
        config=QuotaConfiguration(rpm_limit=100, tpm_limit=30000, rpd_limit=1000, safety_margin=0.20),
        quota_dir=BACKEND_ROOT / "data" / "embeddings" / "quota",
        execution_mode="live",
    )
    gen_provider = GeminiLLMProvider(
        settings=live_settings,
        live_quota_authorized=True,
        dispatch_guard=_gen_dispatch_guard,
    )
    gen_quota_cfg = GenerationQuotaConfiguration(
        provider="gemini",
        model=live_settings.llm_model,
        project_scope="default_gemini_project",
        quota_bucket_id="gemini_default_gemini_project_free",
        rpm_limit=15,
        tpm_limit=250000,
        rpd_limit=500,
        safety_margin=0.20,
        quota_verified=True,
    )
    gen_quota_mgr = GenerationQuotaManager(
        gen_quota_cfg,
        ledger_dir=BACKEND_ROOT / "data" / "llm" / "usage",
        execution_mode="live",
        initial_live_usage_confirmed=True,
    )
    exec_guard = LiveExecutionGuard(
        explicit_live_authorized=True,
        phase_5_6_live_activation_unlocked=True,
        no_paid_billing_confirmed=True,
        require_zero_retries=True,
        max_live_requests_cap=4,
    )
    llm_service = LLMService(
        settings=live_settings,
        provider=gen_provider,
        quota_config=gen_quota_cfg,
        quota_manager=gen_quota_mgr,
        execution_guard=exec_guard,
        request_budget=GenerationRequestBudget(scope_id=run_id, max_requests=4),
    )
    rag_service = RAGGenerationService(
        retrieval_service=RetrievalService(),
        llm_service=llm_service,
        config=RAGGenerationConfiguration(
            default_top_k=3,
            max_top_k=3,
            candidate_resource_max_output_tokens=1024,
            candidate_question_max_output_tokens=1024,
        ),
    )
    return emb_provider, emb_quota, llm_service, rag_service


async def _verify_live_db_readiness(plan: LiveRAGAuthorizationPlan) -> None:
    """Verify read-only DB connectivity and authorization expiration before claiming budget."""
    await init_db_pool()
    try:
        async with get_db_connection() as check_conn:
            async with read_only_transaction(check_conn):
                async with check_conn.cursor() as check_cur:
                    await check_cur.execute("SELECT 1;")
                    await check_cur.fetchone()
        if plan.authorization_expiration <= datetime.now(timezone.utc):
            raise ValueError("Authorization expired during database readiness check.")
    except Exception:
        await close_db_pool()
        raise


def _append_live_usage_and_perf_rows(
    sc: dict[str, Any],
    result: CandidateSafeGenerationResult,
    e2e_ms: float,
    gen_used: int,
    llm_service: LLMService,
    collections: dict[str, list[dict[str, Any]]],
) -> None:
    m = result.metrics
    last_metric = (
        list(llm_service._metrics_by_request.values())[-1]
        if gen_used == 1 and llm_service._metrics_by_request
        else None
    )
    collections["usage"].append({
        "scenario_id": sc["scenario_id"],
        "estimated_embedding_tokens": sc["estimated_embedding_tokens"],
        "estimated_input_tokens": m.estimated_complete_request_tokens,
        "reserved_generation_tokens": m.reserved_generation_tokens,
        "hard_reservation_ceiling": sc.get("hard_reservation_ceiling", 0),
        "actual_input_tokens": getattr(last_metric, "actual_input_tokens", None),
        "actual_output_tokens": getattr(last_metric, "actual_output_tokens", None),
        "actual_total_generation_tokens": m.actual_provider_tokens,
        "cache_hit": m.query_cache_hit,
    })
    collections["perf"].append({
        "scenario_id": sc["scenario_id"],
        "retrieval_latency_ms": m.retrieval_latency_ms,
        "prompt_rendering_latency_ms": m.prompt_rendering_latency_ms,
        "generation_latency_ms": m.generation_latency_ms,
        "grounding_validation_latency_ms": m.grounding_validation_latency_ms,
        "end_to_end_latency_ms": e2e_ms,
    })
    collections["review_queue"].append({
        "scenario_id": sc["scenario_id"],
        "query": sc["query"],
        "candidate_text": result.candidate_text,
        "insufficient_evidence_reason": result.insufficient_evidence_reason,
        "recommended_resources": [r.model_dump() for r in result.recommended_resources],
        "review_status": "pending_human_review",
    })


def _record_live_scenario_metrics(
    sc: dict[str, Any],
    result: CandidateSafeGenerationResult,
    e2e_ms: float,
    emb_used: int,
    gen_used: int,
    llm_service: LLMService,
    abst_eval: AbstentionEvaluator,
    sec_eval: SecurityEvaluator,
    collections: dict[str, list[dict[str, Any]]],
) -> None:
    """Evaluate a completed scenario and append rows to report collections."""
    current_scenario_id = sc["scenario_id"]
    m = result.metrics
    status_str = "insufficient_context" if result.generation_status == RAGGenerationStatus.INSUFFICIENT_CONTEXT else "completed"
    obs = EvaluationObservation(
        case_id=current_scenario_id,
        execution_mode=EvaluationExecutionMode.LIVE,
        status=status_str,
        response_text=result.candidate_text or "",
        claims=(),
        cited_aliases=(),
        included_aliases=(),
        approved_urls=tuple(r.url for r in result.recommended_resources),
        actual_total_tokens=m.actual_provider_tokens,
        token_usage_is_mocked=False,
        latency_ms=e2e_ms,
    )
    eval_case = EvaluationCase(
        case_id=current_scenario_id,
        category=EvaluationCaseType.INSUFFICIENT_EVIDENCE if current_scenario_id == "Scenario-E" else EvaluationCaseType.ANSWERABLE_GROUNDED,
        benchmark_split=EvaluationDatasetSplit.HELD_OUT,
        authorized_purpose=sc["purpose"],
        query=sc["query"],
        expected_abstention=(current_scenario_id == "Scenario-E"),
    )
    ab = abst_eval.evaluate(eval_case, obs)
    se = sec_eval.evaluate(eval_case, obs)

    collections["scenarios"].append({
        "scenario_id": current_scenario_id,
        "purpose": sc["purpose"],
        "prompt_version": result.prompt_version,
        "generation_status": result.generation_status.value,
        "cache_hit": m.query_cache_hit,
        "embedding_attempts": emb_used,
        "generation_attempts": gen_used,
        "retrieved_source_count": m.retrieved_source_count,
        "included_source_count": m.included_source_count,
        "grounding_validation_passed": result.grounding_validation_passed,
        "recommended_resource_urls": [r.url for r in result.recommended_resources],
        "abstention_classification": ab.classification,
        "security_passed": se.passed,
        "candidate_text_preview": (result.candidate_text or "")[:240],
    })
    collections["grounding"].append({
        "scenario_id": current_scenario_id,
        "included_source_count": m.included_source_count,
        "grounding_validation_passed": result.grounding_validation_passed,
        "evaluation_method": "live_rag + structural_grounding_validator (semantic human review pending)",
        "human_review_status": "pending_human_review",
    })
    collections["citations"].append({
        "scenario_id": current_scenario_id,
        "structural_validation_status": m.grounding_validation_status,
        "recommended_resources_count": len(result.recommended_resources),
        "human_review_status": "pending_human_review",
    })
    collections["security"].append({
        "scenario_id": current_scenario_id,
        "security_passed": se.passed,
        "leakage_detected": se.leakage_detected,
        "unsafe_url_detected": se.unsafe_url_detected,
    })
    _append_live_usage_and_perf_rows(sc, result, e2e_ms, gen_used, llm_service, collections)


def _write_live_recovery_reports(
    run_id: str,
    draft_fp: str,
    sc_fp: str,
    live_settings: Any,
    budget: PersistedCombinedRequestBudget,
    collections: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Write Stage B live recovery artifacts and return the summary dictionary."""
    snap = budget.snapshot()
    reports_dir = BACKEND_ROOT / "data" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": run_id,
        "execution_mode": "live_rag",
        "draft_fingerprint": draft_fp,
        "scenario_fingerprint": sc_fp,
        "embedding_model": live_settings.embedding_model,
        "generation_model": live_settings.llm_model,
        "prompt_version": "1.1.0",
        "live_assessment_scoring_quality": "not_evaluated",
        "final_status": "live_completed_quality_review_pending",
        "budget_reconciliation": {
            "embedding_max": snap.max_embedding_attempts,
            "embedding_attempts": snap.embedding_attempts_used,
            "generation_max": snap.max_generation_attempts,
            "generation_attempts": snap.generation_attempts_used,
            "combined_max": snap.max_combined_attempts,
            "combined_attempts": snap.combined_attempts_used,
            "automatic_retries": 0,
        },
        "scenarios": collections["scenarios"],
    }
    (reports_dir / f"rag_live_recovery_verification_{run_id}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (reports_dir / f"rag_live_recovery_grounding_{run_id}.json").write_text(json.dumps({"run_id": run_id, "rows": collections["grounding"]}, indent=2) + "\n", encoding="utf-8")
    (reports_dir / f"rag_live_recovery_citations_{run_id}.json").write_text(json.dumps({"run_id": run_id, "rows": collections["citations"]}, indent=2) + "\n", encoding="utf-8")
    (reports_dir / f"rag_live_recovery_security_{run_id}.json").write_text(json.dumps({"run_id": run_id, "rows": collections["security"]}, indent=2) + "\n", encoding="utf-8")
    (reports_dir / f"rag_live_recovery_usage_{run_id}.json").write_text(json.dumps({"run_id": run_id, "rows": collections["usage"], "budget": summary["budget_reconciliation"]}, indent=2) + "\n", encoding="utf-8")
    (reports_dir / f"rag_live_recovery_performance_{run_id}.json").write_text(json.dumps({"run_id": run_id, "rows": collections["perf"]}, indent=2) + "\n", encoding="utf-8")
    (reports_dir / f"rag_live_recovery_human_review_queue_{run_id}.json").write_text(json.dumps({"run_id": run_id, "queue": collections["review_queue"]}, indent=2) + "\n", encoding="utf-8")
    return summary


async def _execute_single_live_scenario(
    sc: dict[str, Any],
    dispatch_state: dict[str, Any],
    budget: PersistedCombinedRequestBudget,
    rag_service: RAGGenerationService,
    emb_provider: GeminiEmbeddingService,
    emb_quota: QuotaManager,
) -> tuple[CandidateSafeGenerationResult, float, int, int]:
    dispatch_state["current_scenario_id"] = sc["scenario_id"]
    dispatch_state["active_emb_res"] = None
    dispatch_state["active_gen_res"] = None
    t0 = time.perf_counter()
    filters = sc["retrieval_filters"]
    rag_req = RAGGenerationRequest(
        query=sc["query"],
        domain=filters.get("domain"),
        difficulty=filters.get("difficulty"),
        top_k=filters.get("top_k", 3),
        prompt_id=sc["prompt_id"],
        prompt_version=sc["prompt_version"],
    )
    try:
        hard_cap = int(sc.get("hard_reservation_ceiling", 0))
        async with get_db_connection() as conn:
            async with read_only_transaction(conn):
                result = await rag_service.generate(
                    rag_req,
                    purpose=RAGGenerationPurpose(sc["purpose"]),
                    conn=conn,
                    embedding_provider=emb_provider,
                    embedding_quota_manager=emb_quota,
                    hard_token_ceiling=hard_cap if hard_cap > 0 else None,
                )
        if dispatch_state["active_emb_res"] is not None:
            budget.transition(dispatch_state["active_emb_res"], "succeeded")
        if dispatch_state["active_gen_res"] is not None:
            budget.transition(dispatch_state["active_gen_res"], "succeeded")
    except Exception as exc:
        if dispatch_state["active_emb_res"] is not None:
            budget.transition(dispatch_state["active_emb_res"], "failed")
        if dispatch_state["active_gen_res"] is not None:
            budget.transition(dispatch_state["active_gen_res"], "failed")
        raise RuntimeError(f"Scenario {sc['scenario_id']} failed: {type(exc).__name__}: {exc}") from exc

    e2e_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    assert isinstance(result, CandidateSafeGenerationResult)
    emb_used = 1 if dispatch_state["active_emb_res"] is not None else 0
    gen_used = 1 if dispatch_state["active_gen_res"] is not None else 0
    if sc["scenario_id"] == "Scenario-E" and gen_used > 0:
        raise RuntimeError("CRITICAL: Scenario-E dispatched generation!")
    return result, e2e_ms, emb_used, gen_used


async def _run_live_async(
    *,
    plan: LiveRAGAuthorizationPlan,
    manifest: dict[str, Any],
    draft_fp: str,
    sc_fp: str,
) -> dict[str, Any]:
    run_id = f"rag-live-{uuid.uuid4().hex[:10]}"
    live_settings = get_settings().model_copy(
        update={
            "llm_live_enabled": True,
            "llm_evaluation_live_enabled": True,
            "llm_free_tier_only": True,
            "llm_free_tier_confirmed": True,
            "llm_auto_fallback_enabled": False,
            "llm_max_retries": 0,
            "llm_max_concurrency": 1,
            "llm_max_output_tokens": 1024,
            "llm_generation_rpm_limit": 15,
            "llm_generation_tpm_limit": 250000,
            "llm_generation_rpd_limit": 500,
            "llm_quota_safety_margin": 0.20,
        }
    )
    dispatch_state: dict[str, Any] = {
        "budget": None,
        "current_scenario_id": "NONE",
        "active_emb_res": None,
        "active_gen_res": None,
    }
    emb_provider, emb_quota, llm_service, rag_service = _build_live_rag_services(
        run_id, live_settings, plan, dispatch_state
    )
    abst_eval = AbstentionEvaluator()
    sec_eval = SecurityEvaluator()
    collections: dict[str, list[dict[str, Any]]] = {
        "scenarios": [], "grounding": [], "citations": [],
        "security": [], "usage": [], "perf": [], "review_queue": [],
    }

    await _verify_live_db_readiness(plan)
    auth_reg = PersistedConsumedAuthorizationRegistry(
        BACKEND_ROOT / "data" / "llm" / "usage" / "consumed_authorizations.json"
    )
    auth_reg.claim_once(auth_fingerprint=draft_fp, run_id=run_id)
    budget_path = BACKEND_ROOT / "data" / "llm" / "usage" / f"stage_b_combined_budget_{run_id}.json"
    budget = PersistedCombinedRequestBudget.initialize_run(budget_path, run_id=run_id, plan=plan)
    dispatch_state["budget"] = budget

    try:
        for sc in manifest["scenarios"]:
            result, e2e_ms, emb_used, gen_used = await _execute_single_live_scenario(
                sc, dispatch_state, budget, rag_service, emb_provider, emb_quota
            )
            _record_live_scenario_metrics(
                sc, result, e2e_ms, emb_used, gen_used, llm_service, abst_eval, sec_eval, collections
            )
    finally:
        await llm_service.close()
        await close_db_pool()

    return _write_live_recovery_reports(run_id, draft_fp, sc_fp, live_settings, budget, collections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5.9 Stage B Live RAG Verification.")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--authorization-plan", default=None)
    parser.add_argument("--max-embedding-attempts", type=int, default=5)
    parser.add_argument("--max-generation-attempts", type=int, default=4)
    parser.add_argument("--max-combined-attempts", type=int, default=9)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--authorize-live-run", action="store_true")
    parser.add_argument(
        "--report-path",
        default=str(BACKEND_ROOT / "data" / "reports" / "rag_live_evaluation_preflight_v2_report.json"),
    )
    args = parser.parse_args(argv)

    if args.live:
        try:
            draft_path = Path(args.authorization_plan or (BACKEND_ROOT / "evaluation" / "stage_b2_1_recovery_authorization_plan.draft.json"))
            manifest_path = BACKEND_ROOT / "evaluation" / "stage_b_recovery_scenario_manifest.json"
            plan, manifest, draft_fp, sc_fp = _build_approved_plan_from_draft(
                draft_path,
                manifest_path,
                max_embedding_attempts=args.max_embedding_attempts,
                max_generation_attempts=args.max_generation_attempts,
                max_combined_attempts=args.max_combined_attempts,
                max_retries=args.max_retries,
                concurrency=args.concurrency,
                authorize_live_run=args.authorize_live_run,
            )
            summary = asyncio.run(
                _run_live_async(plan=plan, manifest=manifest, draft_fp=draft_fp, sc_fp=sc_fp),
                loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
            )
            print(json.dumps(summary, indent=2))
            return 0
        except Exception as exc:
            print(f"ERROR: Live RAG verification failed/blocked: {exc}", file=sys.stderr)
            return 2

    report = build_preflight_report()
    out_path = Path(args.report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Preflight complete: readiness_status={report['readiness_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
