from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse

from app.database.connection import close_db_pool, get_db_connection, init_db_pool

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage startup initialization and graceful shutdown of resources."""
    try:
        await init_db_pool()
    except RuntimeError:
        logger.error("Application started without an active database pool.")
    try:
        yield
    finally:
        await close_db_pool()


app = FastAPI(
    title="InterviewForge AI",
    version="1.0.0",
    description="RAG-Enhanced Agentic Adaptive Interview Simulator.",
    lifespan=lifespan,
)


@app.get("/", response_model=dict[str, str])
async def root() -> dict[str, str]:
    """Verify that the backend application is running."""
    return {
        "project": "InterviewForge AI",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health", response_model=dict[str, str])
async def health_check() -> dict[str, str]:
    """Verify application availability."""
    return {
        "status": "healthy",
        "service": "InterviewForge Backend",
    }


@app.get("/health/db")
async def database_health_check() -> JSONResponse:
    """Verify PostgreSQL connectivity and pgvector extension availability."""
    try:
        async with get_db_connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1;")
                select_result = await cur.fetchone()

                await cur.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = %s;",
                    ("vector",),
                )
                vector_row = await cur.fetchone()

        if not select_result or select_result[0] != 1:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "unhealthy",
                    "database": "disconnected",
                    "pgvector": "unavailable",
                },
            )

        if not vector_row or not vector_row[0]:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "unhealthy",
                    "database": "connected",
                    "pgvector": "missing",
                },
            )

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "healthy",
                "database": "connected",
                "pgvector": "available",
                "pgvector_version": str(vector_row[0]),
            },
        )
    except Exception:  # noqa: BLE001
        logger.error("Database health check failed.")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unhealthy",
                "database": "unavailable",
            },
        )
