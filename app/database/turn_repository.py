"""Phase 9.3 Asynchronous PostgreSQL repository for interview turns."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.database.connection import get_db_connection
from app.schemas.interview import InterviewTurnRecord

ConnProvider = Callable[[], Any]


def _row_to_turn(row: tuple[Any, ...]) -> InterviewTurnRecord:
    return InterviewTurnRecord(
        turn_id=row[0],
        interview_id=row[1],
        question_id=row[2],
        submission_id=row[3],
        round_number=int(row[4]),
        attempt_number=int(row[5]),
        candidate_answer=row[6],
        answer_input_mode=row[7],
        difficulty=row[8],
        evaluation_score=float(row[9]) if row[9] is not None else None,
        adaptive_decision=row[10],
        candidate_safe_explanation=row[11],
        consumed_scored_round=bool(row[12]),
        is_off_topic=bool(row[13]),
        created_at=row[14],
    )


class PostgresTurnRepository:
    """Persists scored interview turns and off-topic attempts with duplicate protection."""

    def __init__(self, conn_provider: ConnProvider = get_db_connection) -> None:
        self._conn_provider = conn_provider

    async def persist_turn(self, turn: InterviewTurnRecord) -> InterviewTurnRecord:
        """Persist a turn idempotently by (interview_id, submission_id)."""
        insert_sql = """
        INSERT INTO interviewforge.interview_turns (
            turn_id, interview_id, question_id, submission_id, round_number, attempt_number,
            candidate_answer, answer_input_mode, difficulty, evaluation_score,
            adaptive_decision, candidate_safe_explanation, consumed_scored_round,
            is_off_topic, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (interview_id, submission_id) DO NOTHING
        RETURNING turn_id, interview_id, question_id, submission_id, round_number, attempt_number,
                  candidate_answer, answer_input_mode, difficulty, evaluation_score,
                  adaptive_decision, candidate_safe_explanation, consumed_scored_round,
                  is_off_topic, created_at;
        """
        select_sql = """
        SELECT turn_id, interview_id, question_id, submission_id, round_number, attempt_number,
               candidate_answer, answer_input_mode, difficulty, evaluation_score,
               adaptive_decision, candidate_safe_explanation, consumed_scored_round,
               is_off_topic, created_at
        FROM interviewforge.interview_turns
        WHERE interview_id = %s AND submission_id = %s;
        """
        params = (
            turn.turn_id,
            turn.interview_id,
            turn.question_id,
            turn.submission_id,
            turn.round_number,
            turn.attempt_number,
            turn.candidate_answer,
            turn.answer_input_mode,
            turn.difficulty,
            turn.evaluation_score,
            turn.adaptive_decision,
            turn.candidate_safe_explanation,
            turn.consumed_scored_round,
            turn.is_off_topic,
            turn.created_at,
        )
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(insert_sql, params)
                    row = await cur.fetchone()
                    if row is None:
                        await cur.execute(select_sql, (turn.interview_id, turn.submission_id))
                        row = await cur.fetchone()
        return _row_to_turn(row)

    async def get_conversation_history(self, interview_id: str) -> list[InterviewTurnRecord]:
        """Return all persisted turns for an interview in chronological order."""
        sql = """
        SELECT turn_id, interview_id, question_id, submission_id, round_number, attempt_number,
               candidate_answer, answer_input_mode, difficulty, evaluation_score,
               adaptive_decision, candidate_safe_explanation, consumed_scored_round,
               is_off_topic, created_at
        FROM interviewforge.interview_turns
        WHERE interview_id = %s
        ORDER BY created_at ASC, round_number ASC, attempt_number ASC;
        """
        async with self._conn_provider() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, (interview_id,))
                rows = await cur.fetchall()
        return [_row_to_turn(r) for r in rows]
