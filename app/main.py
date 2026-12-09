"""Stateless FastAPI application and SSE endpoints for Placement Autopilot."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.agent import Deliverables, PlacementAgent, RunSession
from app.config import (
    DEFAULT_DEADLINE_DAYS,
    MAX_DEADLINE_DAYS,
    MAX_JOB_DESCRIPTION_CHARS,
    MAX_JOB_URL_CHARS,
    MAX_RESUME_CHARS,
    MIN_DEADLINE_DAYS,
)

logger = logging.getLogger("placement_autopilot.api")
PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public"


class SlidingWindowRateLimiter:
    """In-memory per-instance sliding-window rate limiter per IP."""

    def __init__(self, *, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_ip: str, *, now: float | None = None) -> tuple[bool, int]:
        """Record a request if under limit; return (allowed, retry_after_seconds)."""
        current = now if now is not None else time.monotonic()
        cutoff = current - self.window_seconds
        bucket = self._hits[client_ip]

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (current - bucket[0])) + 1)
            return False, retry_after

        bucket.append(current)
        return True, 0


def _get_client_ip(request: Request) -> str:
    """Resolve client IP for rate limiting."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first_ip = forwarded.split(",", 1)[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _validate_http_url(value: str) -> str:
    """Ensure URL is a non-empty http(s) URL within length limits."""
    cleaned = value.strip()
    if len(cleaned) > MAX_JOB_URL_CHARS:
        raise ValueError(f"job_url must be at most {MAX_JOB_URL_CHARS} characters.")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError("job_url must be a valid http:// or https:// URL.")
    return cleaned


class RunRequest(BaseModel):
    """Input payload to start a stateless Placement Autopilot run."""

    job_url: str = Field(..., min_length=1, max_length=MAX_JOB_URL_CHARS)
    job_description: str = Field(default="", max_length=MAX_JOB_DESCRIPTION_CHARS)
    resume_text: str = Field(..., min_length=10, max_length=MAX_RESUME_CHARS)
    deadline_days: int = Field(
        default=DEFAULT_DEADLINE_DAYS,
        ge=MIN_DEADLINE_DAYS,
        le=MAX_DEADLINE_DAYS,
    )

    @field_validator("job_url")
    @classmethod
    def validate_http_scheme(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("job_description")
    @classmethod
    def validate_job_description_length(cls, value: str) -> str:
        """Trim optional job description and enforce 6000-character cap."""
        cleaned = value.strip()
        if len(cleaned) > MAX_JOB_DESCRIPTION_CHARS:
            raise ValueError(
                f"job_description must be at most {MAX_JOB_DESCRIPTION_CHARS} characters."
            )
        return cleaned

    @field_validator("resume_text")
    @classmethod
    def validate_resume_non_blank(cls, value: str) -> str:
        """Ensure resume_text is non-empty and within the 8000-character limit."""
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("resume_text must contain at least 10 non-whitespace characters.")
        if len(cleaned) > MAX_RESUME_CHARS:
            raise ValueError(f"resume_text must be at most {MAX_RESUME_CHARS} characters.")
        return cleaned


class ApproveRequest(BaseModel):
    """Stateless payload for acknowledging email approval."""

    run_id: str | None = Field(default=None, max_length=128)
    approved: bool = True
    feedback: str = Field(default="", max_length=2000)


class UpdateRequest(BaseModel):
    """Stateless payload carrying current deliverables and a new deadline."""

    job_url: str = Field(..., min_length=1, max_length=MAX_JOB_URL_CHARS)
    deadline_days: int = Field(..., ge=MIN_DEADLINE_DAYS, le=MAX_DEADLINE_DAYS)
    deliverables: Deliverables
    run_id: str | None = Field(default=None, max_length=128)

    @field_validator("job_url")
    @classmethod
    def validate_http_scheme(cls, value: str) -> str:
        return _validate_http_url(value)


def _sse_headers(run_id: str) -> dict[str, str]:
    """Return unbuffered SSE response headers compatible with Vercel and proxies."""
    return {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        "X-Run-ID": run_id,
    }


async def _stream_task_events(
    session: RunSession,
    coro: Any,
) -> AsyncIterator[str]:
    """Run an agent coroutine concurrently and yield SSE frames as events arrive."""
    task = asyncio.create_task(coro)
    try:
        while True:
            event = await session.queue.get()
            if event is None:
                break
            yield event.to_sse()
    finally:
        if not task.done():
            task.cancel()
        with contextlib.suppress(BaseException):
            await task


def create_app(agent: PlacementAgent | None = None) -> FastAPI:
    """Create and configure the stateless Placement Autopilot FastAPI app."""
    active_agent = agent or PlacementAgent()
    settings = active_agent.settings
    limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_per_minute,
        window_seconds=60.0,
    )

    fastapi_app = FastAPI(
        title="Placement Autopilot",
        description="Stateless autonomous AI agent for job research, tailored drafts, and interview prep.",
        version="0.2.0",
    )
    fastapi_app.state.agent = active_agent
    fastapi_app.state.rate_limiter = limiter

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @fastapi_app.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Any:
        """Attach baseline HTTP security headers to every response."""
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        """Return clean 422 errors without echoing raw resume text or sensitive payloads."""
        sanitized = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", []) if part != "body")
            sanitized.append({"field": loc or "body", "message": err.get("msg", "Invalid input")})
        return JSONResponse(
            status_code=422,
            content={"detail": sanitized[0]["message"] if sanitized else "Invalid input", "errors": sanitized},
        )

    router = APIRouter()

    @router.get("/health")
    async def health() -> dict[str, Any]:
        """Return service health and active model configuration (never secrets)."""
        return {
            "status": "ok",
            "model": settings.model_primary,
            "fallback_model": settings.model_fallback,
            "stateless": True,
        }

    @router.post("/run")
    async def start_run(request: Request, payload: RunRequest) -> StreamingResponse:
        """Execute a complete stateless agent run and stream step events via SSE."""
        client_ip = _get_client_ip(request)
        allowed, retry_after = limiter.check(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Maximum {settings.rate_limit_per_minute} runs per minute.",
                headers={"Retry-After": str(retry_after)},
            )

        session = RunSession(
            job_url=payload.job_url,
            job_description=payload.job_description,
            resume_text=payload.resume_text,
            deadline_days=payload.deadline_days,
        )
        return StreamingResponse(
            _stream_task_events(session, active_agent.run(session)),
            media_type="text/event-stream",
            headers=_sse_headers(session.run_id),
        )

    @router.post("/update")
    async def update_deadline(payload: UpdateRequest) -> StreamingResponse:
        """Statelessly re-plan deliverables for a new deadline and stream SSE events."""
        session = RunSession(
            job_url=payload.job_url,
            deadline_days=payload.deadline_days,
            run_id=payload.run_id,
        )
        return StreamingResponse(
            _stream_task_events(session, active_agent.replan_stream(session, payload.deliverables)),
            media_type="text/event-stream",
            headers=_sse_headers(session.run_id),
        )

    @router.post("/approve")
    async def approve_run(payload: ApproveRequest) -> dict[str, Any]:
        """Stateless approval acknowledgment endpoint."""
        return {
            "run_id": payload.run_id or "",
            "status": "approved" if payload.approved else "rejected",
            "approved": payload.approved,
            "feedback": payload.feedback,
        }

    fastapi_app.include_router(router)
    fastapi_app.include_router(router, prefix="/api")

    if PUBLIC_DIR.is_dir():
        fastapi_app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="public")

    return fastapi_app


app = create_app()
