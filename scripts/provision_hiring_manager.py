"""Phase 17A.4 Operator-only hiring manager provisioning script.

Verifies the target email exists in Supabase auth.users with email_confirmed_at,
resolves its authoritative UUID, and idempotently grants hiring_manager role.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import selectors
import sys
from pathlib import Path
from uuid import UUID

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.database.connection import close_db_pool, get_db_connection, init_db_pool

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


async def provision_hiring_manager(email: str, *, apply: bool = False) -> int:
    """Verify Supabase Auth user and idempotently provision hiring_manager role."""
    norm_email = email.strip().lower()
    if "@" not in norm_email:
        logger.error("Invalid email address.")
        return 1
    await init_db_pool()
    try:
        async with get_db_connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        "SELECT id, email_confirmed_at IS NOT NULL FROM auth.users WHERE lower(email) = %s;",
                        (norm_email,),
                    )
                    row = await cur.fetchone()
                    if not row:
                        logger.error("Account not found in Supabase auth.users. User must sign in via Google OAuth first.")
                        return 2
                    user_id: UUID = row[0]
                    if not row[1]:
                        logger.error("Account email is not confirmed in Supabase auth.users.")
                        return 3
                    if not apply:
                        logger.info("DRY-RUN: Verified Supabase user %s; pass --apply to provision hiring_manager.", user_id)
                        return 0
                    await cur.execute(
                        """
                        INSERT INTO interviewforge.user_accounts (user_id, email, role)
                        VALUES (%s, %s, 'hiring_manager')
                        ON CONFLICT (user_id) DO UPDATE
                            SET email = EXCLUDED.email,
                                role = 'hiring_manager',
                                updated_at = NOW();
                        """,
                        (user_id, norm_email),
                    )
        logger.info("Provisioned hiring_manager role for verified user_id=%s.", user_id)
        return 0
    finally:
        await close_db_pool()


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision verified Supabase user as hiring_manager.")
    parser.add_argument("--email", required=True, help="Verified Google/Supabase account email.")
    parser.add_argument("--apply", action="store_true", help="Apply role update (dry-run by default).")
    args = parser.parse_args()
    return asyncio.run(
        provision_hiring_manager(args.email, apply=args.apply),
        loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
    )


if __name__ == "__main__":
    raise SystemExit(main())
