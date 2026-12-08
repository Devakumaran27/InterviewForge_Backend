import argparse
import asyncio
import hashlib
import logging
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.database.connection import close_db_pool, get_db_connection, init_db_pool

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path("migrations")
MIGRATION_LOCK_KEY = 72649182
FILENAME_PATTERN = re.compile(r"^(\d{3})_[a-z0-9_]+\.sql$")


def discover_migrations(migrations_dir: Path = MIGRATIONS_DIR) -> list[dict[str, str]]:
    """Discover ordered SQL migrations and compute SHA-256 checksums."""
    if not migrations_dir.exists():
        raise FileNotFoundError(f"Migrations directory not found: {migrations_dir}")

    items: list[dict[str, str]] = []
    for path in sorted(migrations_dir.glob("*.sql")):
        match = FILENAME_PATTERN.match(path.name)
        if not match:
            raise ValueError(f"Invalid migration filename format: {path.name}")
        sql_text = path.read_text(encoding="utf-8")
        checksum = hashlib.sha256(sql_text.encode("utf-8")).hexdigest()
        items.append(
            {
                "version": match.group(1),
                "filename": path.name,
                "checksum": checksum,
                "sql": sql_text,
            }
        )
    return items


async def run_migrations(apply: bool = False, migrations_dir: Path = MIGRATIONS_DIR) -> int:
    """Inspect or apply SQL migrations (dry-run by default)."""
    migrations = discover_migrations(migrations_dir)
    if not migrations:
        logger.error("No SQL migration files found.")
        return 1

    if not apply:
        logger.info("DRY-RUN MODE (no database changes executed). Discovered %d migrations:", len(migrations))
        for m in migrations:
            logger.info("  [%s] %s (sha256=%s...)", m["version"], m["filename"], m["checksum"][:12])
        logger.info("Pass --apply explicitly after approval to execute against Supabase.")
        return 0

    await init_db_pool()
    try:
        async with get_db_connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT pg_advisory_lock(%s);", (MIGRATION_LOCK_KEY,))
            try:
                applied_map: dict[str, str] = {}
                async with conn.cursor() as cur:
                    await cur.execute(
                        "SELECT to_regclass('interviewforge.schema_migrations');"
                    )
                    reg = await cur.fetchone()
                    if reg and reg[0] is not None:
                        await cur.execute(
                            "SELECT version, checksum_sha256 FROM interviewforge.schema_migrations;"
                        )
                        for ver, chk in await cur.fetchall():
                            applied_map[ver] = chk

                for m in migrations:
                    ver = m["version"]
                    if ver in applied_map:
                        if applied_map[ver] != m["checksum"]:
                            raise RuntimeError(
                                f"Checksum mismatch for already-applied migration {m['filename']}!"
                            )
                        logger.info("Skipping already-applied migration [%s] %s", ver, m["filename"])
                        continue

                    logger.info("Applying migration [%s] %s ...", ver, m["filename"])
                    async with conn.transaction():
                        async with conn.cursor() as cur:
                            await cur.execute(m["sql"])
                            await cur.execute(
                                """
                                INSERT INTO interviewforge.schema_migrations (version, filename, checksum_sha256)
                                VALUES (%s, %s, %s);
                                """,
                                (ver, m["filename"], m["checksum"]),
                            )
                    logger.info("Applied migration [%s] %s", ver, m["filename"])
            finally:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT pg_advisory_unlock(%s);", (MIGRATION_LOCK_KEY,))
    except Exception as exc:  # noqa: BLE001
        logger.error("Migration execution failed: %s", type(exc).__name__)
        return 1
    finally:
        await close_db_pool()

    return 0


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    parser = argparse.ArgumentParser(description="Apply version-controlled SQL migrations.")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Execute pending migrations against Supabase (dry-run by default).",
    )
    args = parser.parse_args()
    return asyncio.run(run_migrations(apply=args.apply))


if __name__ == "__main__":
    sys.exit(main())
