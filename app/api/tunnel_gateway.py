"""Phase 13 Restricted ingress gateway exposing only POST /interviews for n8n Cloud."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import sys
import time

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import httpx

from app.api.dependencies import get_request_id
from app.api.errors import map_exception_to_http
from app.config import get_settings
from app.schemas.interview_api import APIErrorResponse
from app.services.interview_access_service import AuthenticationError, InterviewAccessService

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class _SlidingWindowLimiter:
    """In-memory per-client sliding-window rate limiter for tunnel ingress."""

    def __init__(self, max_requests: int = 20, window_seconds: float = 60.0) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        bucket = self._buckets.setdefault(client_key, deque())
        cutoff = now - self._window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self._max_requests:
            return False
        bucket.append(now)
        return True


def _gateway_error(status_code: int, error_code: str, message: str, request_id: str, *, retryable: bool = False, headers: dict[str, str] | None = None) -> JSONResponse:
    body = APIErrorResponse(
        error_code=error_code,
        message=message,
        request_id=request_id,
        retryable=retryable,
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes | None:
    content_len = request.headers.get("content-length")
    if content_len and content_len.isdigit() and int(content_len) > max_bytes:
        return None
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _get_gateway_access_service(upstream_app: FastAPI) -> InterviewAccessService:
    svc = getattr(upstream_app.state, "interview_access_service", None)
    return svc if svc is not None else InterviewAccessService(get_settings())


def create_restricted_n8n_gateway(
    upstream_app: FastAPI,
    *,
    max_body_bytes: int = 32768,
    max_requests_per_minute: int = 20,
    delegate_lifespan: bool = False,
) -> FastAPI:
    """Create a hardened FastAPI ingress gateway permitting only POST /interviews."""

    @asynccontextmanager
    async def _gateway_lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if delegate_lifespan:
            async with upstream_app.router.lifespan_context(upstream_app):
                yield
        else:
            yield

    gateway = FastAPI(title="InterviewForge n8n Cloud Ingress", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_gateway_lifespan)
    limiter = _SlidingWindowLimiter(max_requests=max_requests_per_minute)

    @gateway.post("/interviews")
    async def forward_create_interview(request: Request) -> JSONResponse:
        rid = get_request_id(request)
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.allow(client_ip):
            return _gateway_error(status.HTTP_429_TOO_MANY_REQUESTS, "rate_limited", "Tunnel rate limit exceeded.", rid, retryable=True, headers={"Retry-After": "10"})
        try:
            _get_gateway_access_service(upstream_app).verify_hiring_manager_key(request.headers.get("x-api-key"))
        except AuthenticationError as exc:
            return _gateway_error(status.HTTP_401_UNAUTHORIZED, "unauthorized", str(exc), rid)
        raw_body = await _read_bounded_body(request, max_body_bytes)
        if raw_body is None:
            return _gateway_error(status.HTTP_413_CONTENT_TOO_LARGE, "payload_too_large", "Request payload exceeds gateway size limit.", rid)
        headers = {k: v for k, v in request.headers.items() if k.lower() in {"x-api-key", "content-type", "x-request-id"}}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=upstream_app, raise_app_exceptions=False), base_url="http://upstream") as client:
            resp = await client.post("/interviews", content=raw_body, headers=headers)
        return JSONResponse(status_code=resp.status_code, content=resp.json())

    @gateway.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
    async def deny_unapproved_routes(request: Request, full_path: str) -> JSONResponse:
        return _gateway_error(status.HTTP_403_FORBIDDEN, "route_forbidden", "Restricted n8n ingress gateway permits only POST /interviews.", get_request_id(request))

    @gateway.exception_handler(RequestValidationError)
    async def _val_err(request: Request, exc: RequestValidationError) -> JSONResponse:
        return map_exception_to_http(ValueError("Invalid request payload."), get_request_id(request))

    @gateway.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        return map_exception_to_http(exc, get_request_id(request))

    return gateway


def create_runtime_gateway() -> FastAPI:
    """Build the restricted ingress gateway wrapping the main FastAPI app for 127.0.0.1:8001."""
    from app.main import app as main_app

    return create_restricted_n8n_gateway(main_app, delegate_lifespan=True)
