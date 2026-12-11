"""Phase 9.3 Asynchronous PostgreSQL repository for competency scores and final reports."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from psycopg.types.json import Jsonb

from app.database.connection import get_db_connection
from app.schemas.interview import AssessmentReportRecord, CompetencyScoreRecord

ConnProvider = Callable[[], Any]


def _row_to_report(row: tuple[Any, ...]) -> AssessmentReportRecord:
    return AssessmentReportRecord(
        report_id=row[0],
        interview_id=row[1],
        overall_score=float(row[2]),
        competency_breakdown=list(row[3] or []),
        strengths=list(row[4] or []),
        knowledge_gaps=list(row[5] or []),
        recommended_resources=list(row[6] or []),
        completion_status=row[7],
        structured_payload=dict(row[8] or {}),
        created_at=row[9],
    )


class PostgresAssessmentRepository:
    """Persists competency score projections and final assessment reports."""

    def __init__(self, conn_provider: ConnProvider = get_db_connection) -> None:
        self._conn_provider = conn_provider

    async def upsert_competency_scores(
        self,
        scores: list[CompetencyScoreRecord],
    ) -> None:
        """Upsert competency scores inside a single transaction."""
        if not scores:
            return
        sql = """
        INSERT INTO interviewforge.competency_scores (
            interview_id, competency_id, skill, rounds_assessed,
            aggregated_score, assessment_evidence, updated_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (interview_id, competency_id) DO UPDATE SET
            skill = EXCLUDED.skill,
            rounds_assessed = EXCLUDED.rounds_assessed,
            aggregated_score = EXCLUDED.aggregated_score,
            assessment_evidence = EXCLUDED.assessment_evidence,
            updated_at = EXCLUDED.updated_at;
        """
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    for item in scores:
                        await cur.execute(
                            sql,
                            (
                                item.interview_id,
                                item.competency_id,
                                item.skill,
                                item.rounds_assessed,
                                item.aggregated_score,
                                Jsonb(item.assessment_evidence),
                                item.updated_at,
                            ),
                        )

    async def get_competency_scores(self, interview_id: str) -> list[CompetencyScoreRecord]:
        """Fetch all competency score projections for an interview."""
        sql = """
        SELECT interview_id, competency_id, skill, rounds_assessed,
               aggregated_score, assessment_evidence, updated_at
        FROM interviewforge.competency_scores
        WHERE interview_id = %s
        ORDER BY competency_id ASC;
        """
        async with self._conn_provider() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, (interview_id,))
                rows = await cur.fetchall()
        return [
            CompetencyScoreRecord(
                interview_id=r[0],
                competency_id=r[1],
                skill=r[2],
                rounds_assessed=int(r[3]),
                aggregated_score=float(r[4]),
                assessment_evidence=list(r[5] or []),
                updated_at=r[6],
            )
            for r in rows
        ]

    async def save_assessment_report(self, report: AssessmentReportRecord) -> AssessmentReportRecord:
        """Persist final assessment report once per interview (idempotent)."""
        insert_sql = """
        INSERT INTO interviewforge.assessment_reports (
            report_id, interview_id, overall_score, competency_breakdown,
            strengths, knowledge_gaps, recommended_resources, completion_status,
            structured_payload, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (interview_id) DO NOTHING
        RETURNING report_id, interview_id, overall_score, competency_breakdown,
                  strengths, knowledge_gaps, recommended_resources, completion_status,
                  structured_payload, created_at;
        """
        params = (
            report.report_id,
            report.interview_id,
            report.overall_score,
            Jsonb(report.competency_breakdown),
            Jsonb(report.strengths),
            Jsonb(report.knowledge_gaps),
            Jsonb(report.recommended_resources),
            report.completion_status,
            Jsonb(report.structured_payload),
            report.created_at,
        )
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(insert_sql, params)
                    row = await cur.fetchone()
                    if row is None:
                        return await self._select_report_with_cursor(cur, report.interview_id)
        return _row_to_report(row)

    async def _select_report_with_cursor(self, cur: Any, interview_id: str) -> AssessmentReportRecord:
        await cur.execute(
            """
            SELECT report_id, interview_id, overall_score, competency_breakdown,
                   strengths, knowledge_gaps, recommended_resources, completion_status,
                   structured_payload, created_at
            FROM interviewforge.assessment_reports WHERE interview_id = %s;
            """,
            (interview_id,),
        )
        return _row_to_report(await cur.fetchone())

    async def get_assessment_report(self, interview_id: str) -> AssessmentReportRecord | None:
        """Retrieve the persisted final assessment report for an interview."""
        sql = """
        SELECT report_id, interview_id, overall_score, competency_breakdown,
               strengths, knowledge_gaps, recommended_resources, completion_status,
               structured_payload, created_at
        FROM interviewforge.assessment_reports
        WHERE interview_id = %s;
        """
        async with self._conn_provider() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, (interview_id,))
                row = await cur.fetchone()
        return _row_to_report(row) if row else None
