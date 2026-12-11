"""Phase 9.7 Persistent Interview Memory & Restart Recovery Demonstration."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.agents.checkpoint import PostgresCheckpointManager
from app.database.connection import close_db_pool, get_db_connection, init_db_pool
from app.schemas.core_ai import AnswerInputMode, UnifiedCandidateAnswer
from app.services.interview_recovery_service import (
    InterviewRecoveryService,
    PersistenceRepositories,
)
from app.services.interview_workflow_service import InterviewWorkflowService
from scripts.demo_interview_workflow import (
    _DemoLangGraphLLM,
    build_offline_workflow_service,
)

REPORT_PATH = ROOT_DIR / "data" / "reports" / "persistent_memory_phase_9_report.json"


async def _cleanup_demo_rows(interview_id: str) -> None:
    async with get_db_connection() as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM interviewforge.interviews WHERE interview_id = %s;", (interview_id,))
                await cur.execute("DELETE FROM interviewforge.checkpoint_writes WHERE thread_id = %s;", (interview_id,))
                await cur.execute("DELETE FROM interviewforge.checkpoint_blobs WHERE thread_id = %s;", (interview_id,))
                await cur.execute("DELETE FROM interviewforge.checkpoints WHERE thread_id = %s;", (interview_id,))


def _make_answer(interview_id: str, question_id: str, text: str) -> UnifiedCandidateAnswer:
    return UnifiedCandidateAnswer(
        session_id=interview_id,
        question_id=question_id,
        input_mode=AnswerInputMode.TEXT,
        final_transcript_text=text,
        is_finalized=True,
    )


async def _open_persistent_service(
    ckpt_mgr: PostgresCheckpointManager,
    repos: PersistenceRepositories,
) -> InterviewWorkflowService:
    saver = await ckpt_mgr.open()
    base = build_offline_workflow_service(llm_provider=_DemoLangGraphLLM())
    return InterviewWorkflowService(
        base._deps,
        checkpointer=saver,
        persistence=repos,
        require_persistent_checkpointer=True,
    )


async def run_live_db_demo() -> dict[str, Any]:
    """Run the 8-round persistent restart recovery demo against Supabase PostgreSQL."""
    interview_id = f"demo_pm_{uuid4().hex[:8]}"
    await init_db_pool()
    ckpt_mgr_1, ckpt_mgr_2 = PostgresCheckpointManager(), PostgresCheckpointManager()
    try:
        repos = PersistenceRepositories.default()
        svc_1 = await _open_persistent_service(ckpt_mgr_1, repos)
        snap = await svc_1.start_interview(
            interview_id=interview_id,
            job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
        )
        for idx in range(3):
            q = snap["prompt"]["candidate_question"]
            ans_text = (
                "Strong technical explanation with clear trade-offs."
                if idx % 2 == 0
                else "Partial explanation of the core idea."
            )
            snap = await svc_1.submit_answer(
                interview_id=interview_id,
                answer=_make_answer(interview_id, q["question_id"], ans_text),
                submission_id=f"sub_{idx + 1}",
            )
        await svc_1.close()
        await ckpt_mgr_1.close()

        svc_2 = await _open_persistent_service(ckpt_mgr_2, repos)
        recovery = InterviewRecoveryService(svc_2.graph, repos)
        snap = await recovery.recover_interview(interview_id)
        recovered_round = snap["current_round"]
        while not snap.get("is_completed"):
            q = snap["prompt"]["candidate_question"]
            r_num = snap["current_round"] + 1
            ans = "Strong technical explanation with clear trade-offs." if r_num % 2 == 1 else "Partial explanation of the core idea."
            snap = await svc_2.submit_answer(
                interview_id=interview_id,
                answer=_make_answer(interview_id, q["question_id"], ans),
                submission_id=f"sub_{r_num}",
            )
        persisted_report = await repos.assessments.get_assessment_report(interview_id)
        turns = await repos.turns.get_conversation_history(interview_id)
        await svc_2.close()
        return {
            "phase": "Phase 9 — Persistent Interview Memory",
            "execution_mode": "postgresql_checkpoint_with_mocked_llm",
            "external_gemini_requests": 0,
            "recovered_at_round": recovered_round,
            "total_persisted_turns": len(turns),
            "final_scored_rounds": snap["current_round"],
            "overall_score": persisted_report.overall_score if persisted_report else None,
            "completion_status": persisted_report.completion_status if persisted_report else None,
            "cleanup_executed": True,
        }
    finally:
        await ckpt_mgr_1.close()
        await ckpt_mgr_2.close()
        await _cleanup_demo_rows(interview_id)
        await close_db_pool()


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    parser = argparse.ArgumentParser(description="Run Phase 9 persistent interview recovery demo.")
    parser.add_argument("--live-db", action="store_true", help="Execute against configured Supabase PostgreSQL.")
    args = parser.parse_args()
    if not args.live_db:
        print("DRY-RUN: Pass --live-db after database approval to execute persistent PostgreSQL demo.")
        return 0
    report = asyncio.run(run_live_db_demo())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
