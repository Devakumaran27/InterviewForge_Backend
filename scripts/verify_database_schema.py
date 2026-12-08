import asyncio
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.database.connection import close_db_pool, get_db_connection, init_db_pool
from app.database.schema_validator import DatabaseSchemaValidator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


async def main_async() -> int:
    await init_db_pool()
    try:
        async with get_db_connection() as conn:
            result = await DatabaseSchemaValidator().validate(conn)
    finally:
        await close_db_pool()

    print(json.dumps(result, indent=2))
    return 0 if result["is_valid"] else 1


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    return asyncio.run(main_async())


if __name__ == "__main__":
    sys.exit(main())
