"""Phase 9 Persistent Interview Memory tests (3 essential test cases)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
import sys
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
import pytest

from app.ai.agents.checkpoint import PostgresCheckpointManager
from app.ai.llm.exceptions import LLMTransientError
from app.database.connection import close_db_pool, get_db_connection, init_db_pool
from app.schemas.core_ai import AnswerInputMode, UnifiedCandidateAnswer
from app.schemas.interview import (
    AssessmentReportRecord,
    CompetencyScoreRecord,
    InterviewRecord,
    InterviewStatus,
    InterviewSubmissionRecord,
    InterviewTurnRecord,
    StaleQuestionError,
    SubmissionConflictError,
    SubmissionProcessingStatus,
)
from app.services.interview_recovery_service import (
    InterviewRecoveryService,
    PersistenceRepositories,
)
from app.services.interview_workflow_service import InterviewWorkflowService
from scripts.demo_interview_workflow import (
    _DemoLangGraphLLM,
    build_offline_workflow_service,
)

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class _MemoryRepoBundle:
    """Offline in-memory repository double used only when INTERVIEWFORGE_RUN_PG_INTEGRATION!=1."""

    def __init__(self) -> None:
        self.interviews_map: dict[str, InterviewRecord] = {}
        self.turns_map: dict[str, list[InterviewTurnRecord]] = {}
        self.scores_map: dict[str, list[CompetencyScoreRecord]] = {}
        self.reports_map: dict[str, AssessmentReportRecord] = {}
        self.subs_map: dict[tuple[str, str], InterviewSubmissionRecord] = {}
        self.locks: dict[str, asyncio.Lock] = {}

    async def create_interview(self, rec: InterviewRecord) -> InterviewRecord:
        self.interviews_map[rec.interview_id] = rec
        return rec

    async def get_interview(self, iid: str) -> InterviewRecord | None:
        return self.interviews_map.get(iid)

    async def update_interview_status(self, iid: str, **kw: Any) -> None:
        rec = self.interviews_map[iid]
        data = rec.model_dump()
        data["interview_status"] = kw["status"]
        if kw.get("completed_scored_rounds") is not None:
            data["completed_scored_rounds"] = kw["completed_scored_rounds"]
        if kw.get("current_competency_id") is not None:
            data["current_competency_id"] = kw["current_competency_id"]
        if kw.get("current_difficulty") is not None:
            data["current_difficulty"] = kw["current_difficulty"]
        self.interviews_map[iid] = InterviewRecord(**data)

    @asynccontextmanager
    async def acquire_interview_lock(self, iid: str, *, timeout_seconds: float = 10.0) -> Any:
        lock = self.locks.setdefault(iid, asyncio.Lock())
        await asyncio.wait_for(lock.acquire(), timeout=timeout_seconds)
        try:
            yield
        finally:
            lock.release()

    async def persist_turn(self, turn: InterviewTurnRecord) -> InterviewTurnRecord:
        turns = self.turns_map.setdefault(turn.interview_id, [])
        for existing in turns:
            if existing.submission_id == turn.submission_id:
                return existing
        turns.append(turn)
        return turn

    async def get_conversation_history(self, iid: str) -> list[InterviewTurnRecord]:
        return list(self.turns_map.get(iid, []))

    async def upsert_competency_scores(self, scores: list[CompetencyScoreRecord]) -> None:
        if scores:
            self.scores_map[scores[0].interview_id] = list(scores)

    async def get_competency_scores(self, iid: str) -> list[CompetencyScoreRecord]:
        return list(self.scores_map.get(iid, []))

    async def save_assessment_report(self, report: AssessmentReportRecord) -> AssessmentReportRecord:
        return self.reports_map.setdefault(report.interview_id, report)

    async def get_assessment_report(self, iid: str) -> AssessmentReportRecord | None:
        return self.reports_map.get(iid)

    async def register_submission(self, rec: InterviewSubmissionRecord) -> tuple[str, InterviewSubmissionRecord]:
        key = (rec.interview_id, rec.submission_id)
        if key in self.subs_map:
            existing = self.subs_map[key]
            if existing.payload_fingerprint != rec.payload_fingerprint:
                raise SubmissionConflictError("submission_id reused with different payload.")
            return ("existing", existing)
        self.subs_map[key] = rec
        return ("new", rec)

    async def mark_submission_completed(self, iid: str, sid: str, res: dict[str, Any]) -> None:
        rec = self.subs_map[(iid, sid)]
        rec.processing_status = SubmissionProcessingStatus.COMPLETED
        rec.candidate_safe_result = res

    async def mark_submission_failed(self, iid: str, sid: str, meta: dict[str, Any]) -> None:
        rec = self.subs_map[(iid, sid)]
        rec.processing_status = SubmissionProcessingStatus.FAILED
        rec.recovery_metadata = meta

    def as_persistence(self) -> PersistenceRepositories:
        return PersistenceRepositories(interviews=self, turns=self, assessments=self, submissions=self)  # type: ignore[arg-type]


def _make_answer(iid: str, qid: str, text: str) -> UnifiedCandidateAnswer:
    return UnifiedCandidateAnswer(
        session_id=iid,
        question_id=qid,
        input_mode=AnswerInputMode.TEXT,
        final_transcript_text=text,
        is_finalized=True,
    )


async def _cleanup_pg_ids(ids: list[str]) -> None:
    async with get_db_connection() as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                for iid in ids:
                    await cur.execute("DELETE FROM interviewforge.interviews WHERE interview_id = %s;", (iid,))
                    await cur.execute("DELETE FROM interviewforge.checkpoint_writes WHERE thread_id = %s;", (iid,))
                    await cur.execute("DELETE FROM interviewforge.checkpoint_blobs WHERE thread_id = %s;", (iid,))
                    await cur.execute("DELETE FROM interviewforge.checkpoints WHERE thread_id = %s;", (iid,))


@asynccontextmanager
async def _persistence_env(llm: Any | None = None) -> Any:
    use_pg = os.getenv("INTERVIEWFORGE_RUN_PG_INTEGRATION") == "1"
    created_ids: list[str] = []
    if use_pg:
        await init_db_pool()
        mgr = PostgresCheckpointManager()
        saver = await mgr.open()
        repos = PersistenceRepositories.default()
        try:
            yield saver, repos, True, created_ids
        finally:
            await mgr.close()
            await _cleanup_pg_ids(created_ids)
            await close_db_pool()
    else:
        bundle = _MemoryRepoBundle()
        yield InMemorySaver(), bundle.as_persistence(), False, created_ids


def test_persistent_interview_and_restart_recovery() -> None:
    async def _run() -> None:
        async with _persistence_env() as (saver, repos, is_pg, created_ids):
            iid = f"test_pm_rec_{uuid4().hex[:8]}"
            created_ids.append(iid)
            base_1 = build_offline_workflow_service(llm_provider=_DemoLangGraphLLM())
            svc_1 = InterviewWorkflowService(
                base_1._deps, checkpointer=saver, persistence=repos, require_persistent_checkpointer=True
            )
            snap = await svc_1.start_interview(
                interview_id=iid,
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
                    interview_id=iid,
                    answer=_make_answer(iid, q["question_id"], ans_text),
                    submission_id=f"sub_{idx + 1}",
                )
            await svc_1.close()

            # Recreate service with same durable saver/repos (or fresh PostgresCheckpointManager)
            mgr_2 = PostgresCheckpointManager() if is_pg else None
            saver_2 = await mgr_2.open() if mgr_2 is not None else saver
            try:
                base_2 = build_offline_workflow_service(llm_provider=_DemoLangGraphLLM())
                svc_2 = InterviewWorkflowService(
                    base_2._deps, checkpointer=saver_2, persistence=repos, require_persistent_checkpointer=True
                )
                snap = await InterviewRecoveryService(svc_2.graph, repos).recover_interview(iid)
                assert snap["current_round"] == 3
                while not snap.get("is_completed"):
                    q = snap["prompt"]["candidate_question"]
                    r_num = snap["current_round"] + 1
                    ans_text = (
                        "Strong technical explanation with clear trade-offs."
                        if r_num % 2 == 1
                        else "Partial explanation of the core idea."
                    )
                    snap = await svc_2.submit_answer(
                        interview_id=iid,
                        answer=_make_answer(iid, q["question_id"], ans_text),
                        submission_id=f"sub_{r_num}",
                    )
                assert snap["current_round"] == 8
                report = await repos.assessments.get_assessment_report(iid)
                assert report is not None and report.overall_score > 0
                await svc_2.close()
            finally:
                if mgr_2 is not None:
                    await mgr_2.close()

    asyncio.run(_run())


def test_idempotency_and_concurrent_submissions() -> None:
    async def _run() -> None:
        async with _persistence_env() as (saver, repos, _, created_ids):
            iid = f"test_pm_idem_{uuid4().hex[:8]}"
            created_ids.append(iid)
            base = build_offline_workflow_service(llm_provider=_DemoLangGraphLLM())
            svc = InterviewWorkflowService(
                base._deps, checkpointer=saver, persistence=repos, require_persistent_checkpointer=True
            )
            try:
                snap = await svc.start_interview(
                    interview_id=iid,
                    job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
                )
                q1 = snap["prompt"]["candidate_question"]
                ans1 = _make_answer(iid, q1["question_id"], "Strong technical explanation with clear trade-offs.")
                r1 = await svc.submit_answer(interview_id=iid, answer=ans1, submission_id="sub_dup")
                r1_dup = await svc.submit_answer(interview_id=iid, answer=ans1, submission_id="sub_dup")
                assert r1_dup["current_round"] == 1 and r1 == r1_dup

                with pytest.raises(SubmissionConflictError):
                    await svc.submit_answer(
                        interview_id=iid,
                        answer=_make_answer(iid, q1["question_id"], "Different conflicting answer text."),
                        submission_id="sub_dup",
                    )
                with pytest.raises(StaleQuestionError):
                    await svc.submit_answer(interview_id=iid, answer=ans1, submission_id="sub_stale")

                q2 = r1["prompt"]["candidate_question"]
                a2 = _make_answer(iid, q2["question_id"], "Strong technical explanation with clear trade-offs.")
                res_concurrent = await asyncio.gather(
                    svc.submit_answer(interview_id=iid, answer=a2, submission_id="sub_c1"),
                    svc.submit_answer(interview_id=iid, answer=a2, submission_id="sub_c2"),
                    return_exceptions=True,
                )
                ok = [r for r in res_concurrent if isinstance(r, dict)]
                errs = [r for r in res_concurrent if isinstance(r, StaleQuestionError)]
                assert len(ok) == 1 and len(errs) == 1
                assert ok[0]["current_round"] == 2
            finally:
                await svc.close()

    asyncio.run(_run())


class _FailingLLM(_DemoLangGraphLLM):
    def __init__(self) -> None:
        super().__init__()
        self.fail_left = 0

    async def generate_structured(self, request: Any) -> Any:
        if request.response_schema.__name__ != "JobDescriptionAnalysisResult" and self.fail_left > 0:
            self.fail_left -= 1
            raise LLMTransientError("503 temporary outage", status_code=503)
        return await super().generate_structured(request)


def test_failure_recovery_and_isolation() -> None:
    async def _run() -> None:
        async with _persistence_env() as (saver, repos, _, created_ids):
            llm = _FailingLLM()
            iid_a, iid_b = f"test_pm_a_{uuid4().hex[:6]}", f"test_pm_b_{uuid4().hex[:6]}"
            created_ids.extend([iid_a, iid_b])
            base = build_offline_workflow_service(llm_provider=llm)
            svc = InterviewWorkflowService(
                base._deps, checkpointer=saver, persistence=repos, require_persistent_checkpointer=True
            )
            try:
                sa = await svc.start_interview(
                    interview_id=iid_a,
                    job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
                )
                sb = await svc.start_interview(
                    interview_id=iid_b,
                    job_description="Looking for a Generative AI Developer with pgvector and Python experience.",
                )
                qa = sa["prompt"]["candidate_question"]
                llm.fail_left = 5
                with pytest.raises(LLMTransientError):
                    await svc.submit_answer(
                        interview_id=iid_a,
                        answer=_make_answer(iid_a, qa["question_id"], "Strong technical explanation with clear trade-offs."),
                        submission_id="sub_fail",
                    )
                rec_a = await repos.interviews.get_interview(iid_a)
                assert rec_a is not None and rec_a.completed_scored_rounds == 0

                llm.fail_left = 0
                recovered_a = await svc.submit_answer(
                    interview_id=iid_a,
                    answer=_make_answer(iid_a, qa["question_id"], "Strong technical explanation with clear trade-offs."),
                    submission_id="sub_fail",
                )
                assert recovered_a["current_round"] == 1
                qb = sb["prompt"]["candidate_question"]
                off_topic = await svc.submit_answer(
                    interview_id=iid_b,
                    answer=_make_answer(iid_b, qb["question_id"], "Can you tell me today's cricket score?"),
                    submission_id="sub_offtopic",
                )
                assert off_topic["current_round"] == 0
                rec_b = await repos.interviews.get_interview(iid_b)
                assert rec_b is not None and rec_b.completed_scored_rounds == 0
                assert "REF_" not in str(off_topic)
            finally:
                await svc.close()

    asyncio.run(_run())
