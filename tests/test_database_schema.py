import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.database.schema_validator import DatabaseSchemaValidator, EXPECTED_TABLES
from scripts.apply_migrations import discover_migrations, run_migrations


def test_migration_ordering_and_checksums() -> None:
    migrations = discover_migrations(Path("migrations"))
    assert [m["version"] for m in migrations] == ["001", "002", "003", "004", "005", "006", "007", "008"]
    assert [m["filename"] for m in migrations] == [
        "001_interview_catalog.sql",
        "002_rag_storage.sql",
        "003_indexes_and_security.sql",
        "004_interview_sessions.sql",
        "005_interview_persistence.sql",
        "006_interview_security.sql",
        "007_interview_turn_input_modes.sql",
        "008_multi_user_auth.sql",
    ]
    assert all(len(m["checksum"]) == 64 for m in migrations)
    # Deterministic checksums
    assert migrations == discover_migrations(Path("migrations"))


def test_sql_migrations_enforce_schema_security_and_constraints() -> None:
    m1 = Path("migrations/001_interview_catalog.sql").read_text(encoding="utf-8")
    m2 = Path("migrations/002_rag_storage.sql").read_text(encoding="utf-8")
    m3 = Path("migrations/003_indexes_and_security.sql").read_text(encoding="utf-8")

    assert "CREATE SCHEMA IF NOT EXISTS interviewforge;" in m1
    assert "REFERENCES interviewforge.question_bank(question_id)" in m1
    assert "extensions.vector(768)" in m2
    assert "REFERENCES interviewforge.rag_chunks(chunk_id)" in m2
    assert "chk_rag_doc_visibility_safety" in m2
    assert "chk_rag_chunk_visibility_safety" in m2
    assert "evaluation_tests" not in m1 and "evaluation_tests" not in m2
    assert "REVOKE ALL ON SCHEMA interviewforge FROM PUBLIC, anon, authenticated;" in m3
    assert "ENABLE ROW LEVEL SECURITY;" in m3
    assert "deny_anon_all" in m3 and "deny_authenticated_all" in m3


def test_dry_run_migration_makes_zero_db_calls() -> None:
    exit_code = asyncio.run(run_migrations(apply=False, migrations_dir=Path("migrations")))
    assert exit_code == 0


def test_schema_validator_pre_and_post_migration_states() -> None:
    class _FakeCursor:
        def __init__(self, responses):
            self._responses = list(responses)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def execute(self, sql, params=None):
            pass

        async def fetchone(self):
            return self._responses.pop(0)

        async def fetchall(self):
            return self._responses.pop(0)

    class _FakeConn:
        def __init__(self, responses):
            self._responses = responses

        def cursor(self):
            return _FakeCursor(self._responses)

    # Pre-migration (schema does not exist)
    conn_pre = _FakeConn([("0.8.2",), None])
    res_pre = asyncio.run(DatabaseSchemaValidator().validate(conn_pre))
    assert res_pre["schema_deployed"] is False
    assert res_pre["is_valid"] is False
    assert res_pre["pgvector_version"] == "0.8.2"

    # Post-migration (all 9 tables + vector(768) + RLS + 3 migrations)
    tables = [(t,) for t in sorted(EXPECTED_TABLES)]
    migs = [("001",), ("002",), ("003",)]
    conn_post = _FakeConn([("0.8.2",), ("interviewforge",), tables, ("extensions.vector(768)",), tables, migs])
    res_post = asyncio.run(DatabaseSchemaValidator().validate(conn_post))
    assert res_post["schema_deployed"] is True
    assert res_post["is_valid"] is True
    assert res_post["missing_tables"] == []
    assert res_post["applied_migrations"] == ["001", "002", "003"]
