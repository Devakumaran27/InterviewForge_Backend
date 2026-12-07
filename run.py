import argparse
import asyncio
import sys

import uvicorn


def main() -> None:
    """Start the FastAPI server with a Psycopg-compatible event loop."""
    parser = argparse.ArgumentParser(description="Run InterviewForge AI backend server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload.")
    args = parser.parse_args()

    loop_mode = "auto"
    if sys.platform == "win32" and not args.reload:
        # Psycopg 3 async mode requires SelectorEventLoop on Windows.
        # Uvicorn defaults to ProactorEventLoop when reload=False on win32;
        # setting WindowsSelectorEventLoopPolicy + loop="none" ensures
        # SelectorEventLoop is used before the event loop is created.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        loop_mode = "none"

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        loop=loop_mode,
    )


if __name__ == "__main__":
    main()
