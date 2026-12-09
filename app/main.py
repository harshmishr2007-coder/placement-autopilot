"""FastAPI application and SSE endpoints for Placement Autopilot."""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.agent import PlacementAgent, RunManager, RunSession
from app.config import (
    DEFAULT_DEADLINE_DAYS,
    MAX_DEADLINE_DAYS,
    MAX_JOB_URL_CHARS,
    MAX_RESUME_CHARS,
    MIN_DEADLINE_DAYS,
)

logger = logging.getLogger("placement_autopilot.api")
STATIC_DIR = Path(__file__).resolve().parent / "static"


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window rate limiter."""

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
    """Resolve client IP for rate limiting without trusting arbitrary extra headers."""
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        first_ip = forwarded.split(",", 1)[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class RunRequest(BaseModel):
    """Input payload to start a Placement Autopilot run."""

    job_url: str = Field(..., min_length=1, max_length=MAX_JOB_URL_CHARS)
    resume_text: str = Field(..., min_length=10, max_length=MAX_RESUME_CHARS)
    deadline_days: int = Field(
        default=DEFAULT_DEADLINE_DAYS,
        ge=MIN_DEADLINE_DAYS,
        le=MAX_DEADLINE_DAYS,
    )
    require_approval: bool = Field(
        default=False,
        description="If true, pause SSE stream at awaiting_approval until POST /approve.",
    )

    @field_validator("job_url")
    @classmethod
    def validate_http_scheme(cls, value: str) -> str:
        """Ensure job_url is a non-empty http(s) URL within length limits."""
        cleaned = value.strip()
        if len(cleaned) > MAX_JOB_URL_CHARS:
            raise ValueError(f"job_url must be at most {MAX_JOB_URL_CHARS} characters.")
        parsed = urlsplit(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("job_url must be a valid http:// or https:// URL.")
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
    """Payload for approving or rejecting a run's deliverables."""

    run_id: str = Field(..., min_length=1, max_length=128)
    approved: bool = True
    feedback: str = Field(default="", max_length=2000)


class UpdateRequest(BaseModel):
    """Payload for changing the prep-plan deadline mid-run or post-draft."""

    run_id: str = Field(..., min_length=1, max_length=128)
    deadline_days: int = Field(..., ge=MIN_DEADLINE_DAYS, le=MAX_DEADLINE_DAYS)


async def _stream_session_events(
    session: RunSession,
    queue: Any,
) -> AsyncIterator[str]:
    """Yield SSE-formatted frames for a pre-subscribed RunSession queue."""
    try:
        while True:
            event = await queue.get()
            if event is None:
                break
            yield event.to_sse()
    finally:
        if queue in session._subscribers:
            session._subscribers.remove(queue)


def create_app(agent: PlacementAgent | None = None) -> FastAPI:
    """Create and configure the Placement Autopilot FastAPI app."""
    manager = RunManager(agent=agent)
    settings = manager.agent.settings
    limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_per_minute,
        window_seconds=60.0,
    )

    fastapi_app = FastAPI(
        title="Placement Autopilot",
        description="Autonomous AI agent for job research, tailored application drafts, and interview prep.",
        version="0.1.0",
    )
    fastapi_app.state.run_manager = manager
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

    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        """Return service health and active model configuration (never secrets)."""
        active_statuses = {"pending", "running", "awaiting_approval"}
        active_runs = sum(1 for run in manager.runs.values() if run.status in active_statuses)
        return {
            "status": "ok",
            "model": settings.model_primary,
            "fallback_model": settings.model_fallback,
            "active_runs": active_runs,
        }

    @fastapi_app.post("/run")
    async def start_run(request: Request, payload: RunRequest) -> StreamingResponse:
        """Start an autonomous agent run and stream step events over SSE."""
        client_ip = _get_client_ip(request)
        allowed, retry_after = limiter.check(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Maximum {settings.rate_limit_per_minute} runs per minute.",
                headers={"Retry-After": str(retry_after)},
            )

        session = manager.create_run(
            job_url=payload.job_url,
            resume_text=payload.resume_text,
            deadline_days=payload.deadline_days,
            require_approval=payload.require_approval,
        )
        queue = session.subscribe()
        stream = _stream_session_events(session, queue)
        manager.start_run(session)
        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Run-ID": session.run_id,
            },
        )

    @fastapi_app.post("/approve")
    async def approve_run(payload: ApproveRequest) -> dict[str, Any]:
        """Approve or reject deliverables for an existing run."""
        session = manager.get_run(payload.run_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run '{payload.run_id}' not found.",
            )
        if session.status == "failed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot approve a failed run.",
            )

        session.set_approval(approved=payload.approved, feedback=payload.feedback)
        return {
            "run_id": session.run_id,
            "status": session.status,
            "approved": payload.approved,
            "feedback": payload.feedback,
            "deliverables": session.deliverables.model_dump() if session.deliverables else None,
        }

    @fastapi_app.post("/update")
    async def update_deadline(payload: UpdateRequest) -> dict[str, Any]:
        """Update the target deadline (N days) mid-run or post-draft and re-plan."""
        session = manager.get_run(payload.run_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run '{payload.run_id}' not found.",
            )
        try:
            return await manager.agent.update_deadline(session, payload.deadline_days)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

    if STATIC_DIR.is_dir():
        fastapi_app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return fastapi_app


app = create_app()
