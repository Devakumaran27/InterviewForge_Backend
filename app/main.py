from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.ai.agents.checkpoint import PostgresCheckpointManager
from app.ai.agents.mcp_client import MCPToolInvocationError
from app.ai.llm.exceptions import (
    LLMConfigurationError,
    LLMDailyQuotaExhaustedError,
    LLMLiveDisabledError,
    LLMQuotaWaitExceededError,
    LLMRateLimitError,
    LLMRequestBudgetExhaustedError,
    LLMTimeoutError,
    LLMTransientError,
)
from app.ai.security.exceptions import InputSecurityError, PromptInjectionBlockedError
from app.ai.speech.gemini_stt import VoiceExecutionGuard
from app.ai.speech.provider_factory import create_stt_provider, create_tts_provider
from app.api.dependencies import get_request_id
from app.api.errors import InterviewStateConflictError, ResourceNotFoundError, map_exception_to_http
from app.api.routes import auth_router, interviews_router, ownership_router, voice_router
from app.api.runtime import build_runtime_workflow_deps
from app.config import get_settings
from app.database.connection import close_db_pool, get_db_connection, init_db_pool
from app.database.ownership_repository import PostgresOwnershipRepository
from app.schemas.interview import (
    InterviewCompletedError,
    InterviewLockTimeoutError,
    StaleQuestionError,
    SubmissionConflictError,
)
from app.services.interview_access_service import (
    AuthenticationError,
    AuthorizationError,
    InterviewAccessService,
)
from app.services.interview_recovery_service import PersistenceRepositories
from app.services.interview_workflow_service import InterviewWorkflowService
from app.services.pdf_report_service import PDFRenderError, PDFReportService
from app.services.voice_interview_bridge import VoiceInterviewBridge
from app.services.voice_session_service import VoiceSessionManager
from app.services.voice_synthesis_service import VoiceSynthesisService

logger = logging.getLogger(__name__)


async def _init_interview_runtime(app_instance: FastAPI) -> None:
    if getattr(app_instance.state, "interview_workflow_service", None) is not None:
        return
    settings = get_settings()
    ckpt_mgr = PostgresCheckpointManager()
    try:
        saver = await ckpt_mgr.open()
        deps = await build_runtime_workflow_deps(settings)
        repos = PersistenceRepositories.default()
        svc = InterviewWorkflowService(
            deps, checkpointer=saver, persistence=repos, require_persistent_checkpointer=True
        )
        app_instance.state.checkpoint_manager = ckpt_mgr
        app_instance.state.persistence_repos = repos
        app_instance.state.ownership_repository = PostgresOwnershipRepository()
        app_instance.state.interview_access_service = InterviewAccessService(settings)
        app_instance.state.interview_workflow_service = svc
        app_instance.state.pdf_report_service = PDFReportService()
        if settings.voice_live_enabled and int(os.environ.get("WEB_CONCURRENCY", "1")) > 1:
            raise RuntimeError("Live voice streaming requires a single Uvicorn worker (WEB_CONCURRENCY=1).")
        voice_guard = VoiceExecutionGuard(
            settings,
            ledger_dir=settings.voice_usage_ledger_path,
            require_persistent_ledger=settings.voice_live_enabled,
        )
        synth_svc = VoiceSynthesisService(
            settings=settings,
            tts_provider=create_tts_provider(settings, use_mock=not settings.voice_live_enabled, guard=voice_guard),
        ) if settings.voice_live_enabled else None
        bridge = VoiceInterviewBridge(workflow_service=svc, synthesis_service=synth_svc)
        stt_factory = lambda: create_stt_provider(settings, use_mock=not settings.voice_live_enabled, guard=voice_guard)
        if settings.voice_live_enabled:
            stt_factory()
        app_instance.state.voice_execution_guard = voice_guard
        app_instance.state.voice_synthesis_service = synth_svc
        app_instance.state.voice_session_manager = VoiceSessionManager(
            settings=settings,
            access_service=app_instance.state.interview_access_service,
            stt_provider_factory=stt_factory,
            emit_transcript_events=True,
            bridge=bridge,
            ownership_repo=app_instance.state.ownership_repository,
        )
    except Exception as exc:  # noqa: BLE001
        await ckpt_mgr.close()
        logger.error("Interview runtime initialization failed: %s", type(exc).__name__)
        if settings.llm_live_enabled or settings.voice_live_enabled:
            raise


@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
    """Manage startup initialization and graceful shutdown of resources."""
    try:
        await init_db_pool()
        await _init_interview_runtime(app_instance)
    except RuntimeError:
        logger.error("Application started without an active database pool.")
    try:
        yield
    finally:
        svc = getattr(app_instance.state, "interview_workflow_service", None)
        if svc is not None:
            await svc.close()
        pdf_svc = getattr(app_instance.state, "pdf_report_service", None)
        if pdf_svc is not None:
            pdf_svc.close()
        synth_svc = getattr(app_instance.state, "voice_synthesis_service", None)
        if synth_svc is not None:
            await synth_svc.close()
        voice_guard = getattr(app_instance.state, "voice_execution_guard", None)
        if voice_guard is not None:
            voice_guard.close()
        ckpt = getattr(app_instance.state, "checkpoint_manager", None)
        if ckpt is not None:
            await ckpt.close()
        await close_db_pool()


_EXPECTED_API_EXCEPTIONS: tuple[type[Exception], ...] = (
    AuthenticationError,
    AuthorizationError,
    ResourceNotFoundError,
    SubmissionConflictError,
    StaleQuestionError,
    InterviewCompletedError,
    InterviewStateConflictError,
    PromptInjectionBlockedError,
    InputSecurityError,
    LLMLiveDisabledError,
    LLMRateLimitError,
    LLMDailyQuotaExhaustedError,
    LLMQuotaWaitExceededError,
    LLMTimeoutError,
    LLMTransientError,
    LLMConfigurationError,
    LLMRequestBudgetExhaustedError,
    MCPToolInvocationError,
    InterviewLockTimeoutError,
    PDFRenderError,
)


async def _expected_api_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return map_exception_to_http(exc, get_request_id(request))


def _configure_app(app_instance: FastAPI) -> None:
    settings = get_settings()
    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=settings.interview_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
    )
    for exc_cls in _EXPECTED_API_EXCEPTIONS:
        app_instance.add_exception_handler(exc_cls, _expected_api_error_handler)
    app_instance.include_router(auth_router)
    app_instance.include_router(interviews_router)
    app_instance.include_router(ownership_router)
    app_instance.include_router(voice_router)


app = FastAPI(
    title="InterviewForge AI",
    version="1.0.0",
    description="RAG-Enhanced Agentic Adaptive Interview Simulator.",
    lifespan=lifespan,
)
_configure_app(app)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return sanitized 422 APIErrorResponse for schema validation errors."""
    return map_exception_to_http(ValueError("Invalid request payload."), get_request_id(request))


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Map unexpected errors to sanitized 500 APIErrorResponse."""
    return map_exception_to_http(exc, get_request_id(request))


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
                "interview_runtime_ready": getattr(app.state, "interview_workflow_service", None) is not None,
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
