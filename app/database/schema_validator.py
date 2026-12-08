from typing import Any

from psycopg import AsyncConnection

EXPECTED_TABLES: tuple[str, ...] = (
    "schema_migrations",
    "job_descriptions",
    "question_bank",
    "evaluation_rubrics",
    "learning_resources",
    "rag_documents",
    "rag_chunks",
    "rag_embeddings",
    "ingestion_runs",
)


class DatabaseSchemaValidator:
    """Inspects and validates the interviewforge PostgreSQL & pgvector schema."""

    def __init__(self, schema_name: str = "interviewforge") -> None:
        self.schema_name = schema_name

    async def validate(self, conn: AsyncConnection) -> dict[str, Any]:
        errors: list[str] = []
        warnings: list[str] = []

        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT extversion FROM pg_extension WHERE extname = %s;",
                ("vector",),
            )
            vec_row = await cur.fetchone()
            pgvector_version = str(vec_row[0]) if vec_row else None
            if not pgvector_version:
                errors.append("pgvector extension is not installed.")

            await cur.execute(
                "SELECT schema_name FROM information_schema.schemata WHERE schema_name = %s;",
                (self.schema_name,),
            )
            schema_exists = (await cur.fetchone()) is not None
            if not schema_exists:
                return {
                    "schema_deployed": False,
                    "is_valid": False,
                    "pgvector_version": pgvector_version,
                    "tables_found": [],
                    "missing_tables": list(EXPECTED_TABLES),
                    "vector_column_type": None,
                    "rls_enabled_tables": [],
                    "applied_migrations": [],
                    "errors": errors + [f"Schema '{self.schema_name}' is not deployed yet (pre-migration state)."],
                    "warnings": warnings,
                }

            await cur.execute(
                """
                SELECT table_name FROM information_schema.tables
                WHERE table_schema = %s
                ORDER BY table_name;
                """,
                (self.schema_name,),
            )
            tables_found = [r[0] for r in await cur.fetchall()]
            missing_tables = [t for t in EXPECTED_TABLES if t not in tables_found]
            if missing_tables:
                errors.append(f"Missing expected tables: {missing_tables}")

            await cur.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s AND c.relname = 'rag_embeddings' AND a.attname = 'embedding';
                """,
                (self.schema_name,),
            )
            vec_col_row = await cur.fetchone()
            vector_col_type = str(vec_col_row[0]) if vec_col_row else None
            if "rag_embeddings" in tables_found and (not vector_col_type or "768" not in vector_col_type):
                errors.append(f"Expected vector(768) column on rag_embeddings, got {vector_col_type}.")

            await cur.execute(
                """
                SELECT relname FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s AND relkind = 'r' AND relrowsecurity = TRUE
                ORDER BY relname;
                """,
                (self.schema_name,),
            )
            rls_tables = [r[0] for r in await cur.fetchall()]
            if len(rls_tables) < len(tables_found):
                warnings.append("Not all tables have RLS enabled.")

            applied_migrations: list[str] = []
            if "schema_migrations" in tables_found:
                await cur.execute(
                    f"SELECT version FROM {self.schema_name}.schema_migrations ORDER BY version;"
                )
                applied_migrations = [r[0] for r in await cur.fetchall()]

        return {
            "schema_deployed": True,
            "is_valid": len(errors) == 0,
            "pgvector_version": pgvector_version,
            "tables_found": tables_found,
            "missing_tables": missing_tables,
            "vector_column_type": vector_col_type,
            "rls_enabled_tables": rls_tables,
            "applied_migrations": applied_migrations,
            "errors": errors,
            "warnings": warnings,
        }
