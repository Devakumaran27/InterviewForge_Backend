"""Phase 6.8 Deterministic Adaptive Difficulty Engine."""

from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from app.ai.core.rubric_evaluator import MODERATE_SCORE_THRESHOLD, STRONG_SCORE_THRESHOLD
from app.schemas.core_ai import (
    AdaptiveDifficultyDecision,
    AdaptiveDifficultyRequest,
    CompetencyItem,
)
from app.schemas.question import DifficultyLevel

MIN_INTERVIEW_SCORED_ROUNDS = 8
_DIFFICULTY_ORDER: tuple[DifficultyLevel, ...] = ("easy", "medium", "hard")


def _step_up(level: DifficultyLevel) -> DifficultyLevel:
    idx = _DIFFICULTY_ORDER.index(level)
    return _DIFFICULTY_ORDER[min(idx + 1, len(_DIFFICULTY_ORDER) - 1)]


def _step_down(level: DifficultyLevel) -> DifficultyLevel:
    idx = _DIFFICULTY_ORDER.index(level)
    return _DIFFICULTY_ORDER[max(idx - 1, 0)]


def _select_next_unassessed_competency(
    req: AdaptiveDifficultyRequest,
) -> CompetencyItem | None:
    assessed_counts = {
        h.competency_id: h.rounds_assessed for h in req.competency_history
    }
    candidates = [
        c
        for c in req.competency_profile.competencies
        if c.competency_id != req.current_competency_id
        and assessed_counts.get(c.competency_id, 0) == 0
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda c: (0 if c.priority == "required" else 1, -c.weight, c.competency_id)
    )
    return candidates[0]


def _rounds_on_current_competency(req: AdaptiveDifficultyRequest) -> int:
    for item in req.competency_history:
        if item.competency_id == req.current_competency_id:
            return max(1, item.rounds_assessed)
    return 1


def _find_competency_skill(req: AdaptiveDifficultyRequest, competency_id: str) -> str:
    for item in req.competency_profile.competencies:
        if item.competency_id == competency_id:
            return item.skill
    return competency_id


def _apply_difficulty_availability(
    target: DifficultyLevel,
    available: list[DifficultyLevel] | None,
    existing_fallback: str | None,
) -> tuple[DifficultyLevel, str | None]:
    if not available or target in available:
        return target, existing_fallback
    target_idx = _DIFFICULTY_ORDER.index(target)
    closest = min(
        available,
        key=lambda lvl: abs(_DIFFICULTY_ORDER.index(lvl) - target_idx),
    )
    reason = f"Requested difficulty '{target}' unavailable; fell back to '{closest}'."
    return closest, reason


class AdaptiveDifficultyEngine:
    """Deterministic adaptive routing engine over validated evaluation & gap outputs."""

    def decide(self, request: AdaptiveDifficultyRequest) -> AdaptiveDifficultyDecision:
        """Compute the next interview difficulty, action, and target competency."""
        req = (
            request
            if isinstance(request, AdaptiveDifficultyRequest)
            else AdaptiveDifficultyRequest.model_validate(request)
        )
        if req.evaluation_result.evaluation_status != "completed":
            raise ValueError("Invalid or incomplete evaluation cannot advance the interview.")

        min_rounds = max(MIN_INTERVIEW_SCORED_ROUNDS, req.planned_scored_rounds)
        if req.completed_scored_rounds >= min_rounds:
            return AdaptiveDifficultyDecision(
                previous_difficulty=req.current_difficulty,
                next_difficulty=req.current_difficulty,
                next_action="complete_interview",
                target_competency_id=req.current_competency_id,
                target_concept=None,
                reason_code="planned_rounds_completed",
                decision_summary=(
                    f"Completed {req.completed_scored_rounds} valid scored rounds. "
                    "Ready to finalize interview assessment."
                ),
                completed_scored_rounds=req.completed_scored_rounds,
                fallback_reason=req.fallback_reason,
            )

        score = req.evaluation_result.normalized_score
        if score >= STRONG_SCORE_THRESHOLD:
            return self._route_strong(req)
        if score >= MODERATE_SCORE_THRESHOLD:
            return self._route_moderate(req)
        return self._route_weak(req)

    def _route_strong(self, req: AdaptiveDifficultyRequest) -> AdaptiveDifficultyDecision:
        skill = _find_competency_skill(req, req.current_competency_id)
        next_comp = _select_next_unassessed_competency(req)
        rounds_here = _rounds_on_current_competency(req)

        if req.current_difficulty == "hard" or (next_comp and rounds_here >= 2):
            if next_comp is not None:
                nxt, fb = _apply_difficulty_availability(
                    next_comp.initial_difficulty, req.available_difficulties, req.fallback_reason
                )
                return AdaptiveDifficultyDecision(
                    previous_difficulty=req.current_difficulty,
                    next_difficulty=nxt,
                    next_action="switch_competency",
                    target_competency_id=next_comp.competency_id,
                    target_concept=None,
                    reason_code="strong_performance_switch_competency",
                    decision_summary=(
                        f"Strong understanding of {skill}. Switching to {next_comp.skill}."
                    ),
                    completed_scored_rounds=req.completed_scored_rounds,
                    fallback_reason=fb,
                )
            nxt, fb = _apply_difficulty_availability(
                "hard", req.available_difficulties, req.fallback_reason
            )
            return AdaptiveDifficultyDecision(
                previous_difficulty=req.current_difficulty,
                next_difficulty=nxt,
                next_action="maintain_difficulty",
                target_competency_id=req.current_competency_id,
                target_concept=None,
                reason_code="strong_at_hard_ceiling",
                decision_summary=f"Strong understanding of {skill}. Maintaining hard difficulty.",
                completed_scored_rounds=req.completed_scored_rounds,
                fallback_reason=fb,
            )

        nxt, fb = _apply_difficulty_availability(
            _step_up(req.current_difficulty), req.available_difficulties, req.fallback_reason
        )
        return AdaptiveDifficultyDecision(
            previous_difficulty=req.current_difficulty,
            next_difficulty=nxt,
            next_action="increase_difficulty",
            target_competency_id=req.current_competency_id,
            target_concept=None,
            reason_code="strong_performance_step_up",
            decision_summary=f"Strong understanding of {skill}. Increasing difficulty to {nxt}.",
            completed_scored_rounds=req.completed_scored_rounds,
            fallback_reason=fb,
        )

    def _route_moderate(self, req: AdaptiveDifficultyRequest) -> AdaptiveDifficultyDecision:
        skill = _find_competency_skill(req, req.current_competency_id)
        gap = req.knowledge_gap_result.priority_gap
        next_comp = _select_next_unassessed_competency(req)
        rounds_here = _rounds_on_current_competency(req)

        if gap is not None and (rounds_here < 3 or next_comp is None):
            nxt, fb = _apply_difficulty_availability(
                req.current_difficulty, req.available_difficulties, req.fallback_reason
            )
            return AdaptiveDifficultyDecision(
                previous_difficulty=req.current_difficulty,
                next_difficulty=nxt,
                next_action="probe_knowledge_gap",
                target_competency_id=req.current_competency_id,
                target_concept=gap.concept_name,
                reason_code="moderate_performance_probe_gap",
                decision_summary=(
                    f"Partial understanding of {skill}. Probing {gap.concept_name}."
                ),
                completed_scored_rounds=req.completed_scored_rounds,
                fallback_reason=fb,
            )

        if next_comp is not None:
            nxt, fb = _apply_difficulty_availability(
                next_comp.initial_difficulty, req.available_difficulties, req.fallback_reason
            )
            return AdaptiveDifficultyDecision(
                previous_difficulty=req.current_difficulty,
                next_difficulty=nxt,
                next_action="switch_competency",
                target_competency_id=next_comp.competency_id,
                target_concept=None,
                reason_code="moderate_performance_switch_competency",
                decision_summary=(
                    f"Current competency {skill} assessed. Switching to {next_comp.skill}."
                ),
                completed_scored_rounds=req.completed_scored_rounds,
                fallback_reason=fb,
            )

        nxt, fb = _apply_difficulty_availability(
            req.current_difficulty, req.available_difficulties, req.fallback_reason
        )
        return AdaptiveDifficultyDecision(
            previous_difficulty=req.current_difficulty,
            next_difficulty=nxt,
            next_action="maintain_difficulty",
            target_competency_id=req.current_competency_id,
            target_concept=None,
            reason_code="moderate_performance_maintain",
            decision_summary=f"Moderate performance on {skill}. Maintaining {nxt} difficulty.",
            completed_scored_rounds=req.completed_scored_rounds,
            fallback_reason=fb,
        )

    def _route_weak(self, req: AdaptiveDifficultyRequest) -> AdaptiveDifficultyDecision:
        skill = _find_competency_skill(req, req.current_competency_id)
        gap = req.knowledge_gap_result.priority_gap
        next_comp = _select_next_unassessed_competency(req)
        rounds_here = _rounds_on_current_competency(req)

        if next_comp is not None and rounds_here >= 2:
            nxt, fb = _apply_difficulty_availability(
                "easy", req.available_difficulties, req.fallback_reason
            )
            return AdaptiveDifficultyDecision(
                previous_difficulty=req.current_difficulty,
                next_difficulty=nxt,
                next_action="switch_competency",
                target_competency_id=next_comp.competency_id,
                target_concept=None,
                reason_code="weak_performance_switch_competency",
                decision_summary=(
                    f"Difficulty explaining {skill}. Switching to {next_comp.skill} at {nxt}."
                ),
                completed_scored_rounds=req.completed_scored_rounds,
                fallback_reason=fb,
            )

        stepped = _step_down(req.current_difficulty)
        nxt, fb = _apply_difficulty_availability(
            stepped, req.available_difficulties, req.fallback_reason
        )
        action = "decrease_difficulty" if nxt != req.current_difficulty else "probe_knowledge_gap"
        target_concept = gap.concept_name if gap is not None else None
        reason_code = (
            "weak_performance_step_down"
            if action == "decrease_difficulty"
            else "weak_at_easy_floor_probe_foundational"
        )
        return AdaptiveDifficultyDecision(
            previous_difficulty=req.current_difficulty,
            next_difficulty=nxt,
            next_action=action,
            target_competency_id=req.current_competency_id,
            target_concept=target_concept,
            reason_code=reason_code,
            decision_summary=(
                f"Difficulty explaining {skill}. Moving to a foundational {nxt} question."
            ),
            completed_scored_rounds=req.completed_scored_rounds,
            fallback_reason=fb,
        )

    def as_runnable(self) -> RunnableLambda[AdaptiveDifficultyRequest, AdaptiveDifficultyDecision]:
        """Expose AdaptiveDifficultyEngine.decide as a langchain-core RunnableLambda."""
        return RunnableLambda(self.decide, name="core_ai:adaptive_difficulty_engine")
