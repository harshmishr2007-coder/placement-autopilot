"""Autonomous Placement Autopilot agent powered by Gemini function calling."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from app.config import (
    CRITIC_PASS_THRESHOLD,
    DEFAULT_DEADLINE_DAYS,
    MAX_AGENT_STEPS,
    RETRY_BASE_DELAYS,
    RETRY_MAX_ATTEMPTS,
    RETRYABLE_STATUS_CODES,
    Settings,
    get_gemini_api_key,
)
from app.tools import read_page, save_output, search_web

logger = logging.getLogger("placement_autopilot.agent")


class Deliverables(BaseModel):
    """Structured deliverables produced by Placement Autopilot."""

    company_brief: str = Field(..., min_length=1)
    tailored_resume_summary: str = Field(..., min_length=1)
    cover_email_draft: str = Field(..., min_length=1)
    prep_plan: str = Field(..., min_length=1)


class CriticResult(BaseModel):
    """Structured quality assessment from the critic model call."""

    score: int = Field(..., ge=1, le=10)
    weaknesses: list[str] = Field(default_factory=list)
    passed: bool = False


class AgentEvent(BaseModel):
    """Single recorded step/event emitted during an agent run."""

    event_id: int
    run_id: str
    timestamp: str
    step: int
    type: str
    data: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        """Serialize event into Server-Sent Events wire format."""
        payload = self.model_dump_json()
        return f"id: {self.event_id}\nevent: {self.type}\ndata: {payload}\n\n"


class RunSession:
    """Mutable state and event stream for a single autonomous agent run."""

    def __init__(
        self,
        *,
        run_id: str,
        job_url: str,
        resume_text: str,
        deadline_days: int = DEFAULT_DEADLINE_DAYS,
        require_approval: bool = False,
    ) -> None:
        self.run_id = run_id
        self.job_url = job_url
        self.resume_text = resume_text
        self.deadline_days = deadline_days
        self.require_approval = require_approval
        self.status: str = "pending"
        self.events: list[AgentEvent] = []
        self.deliverables: Deliverables | None = None
        self.critic: CriticResult | None = None
        self.revised: bool = False
        self.approval_feedback: str = ""
        self.error: str | None = None
        self.active_model: str | None = None
        self.partial_outputs: dict[str, str] = {}

        self._pending_deadline_days: int | None = None
        self._subscribers: list[asyncio.Queue[AgentEvent | None]] = []
        self._approval_event = asyncio.Event()
        self._lock = asyncio.Lock()

    def subscribe(self) -> asyncio.Queue[AgentEvent | None]:
        """Register a subscriber queue, pre-populated with existing events."""
        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
        for event in self.events:
            queue.put_nowait(event)
        if self.status in {"completed", "approved", "rejected", "failed"} and not self.require_approval:
            queue.put_nowait(None)
        elif self.status in {"approved", "rejected", "failed"}:
            queue.put_nowait(None)
        self._subscribers.append(queue)
        return queue

    def emit(self, event_type: str, *, step: int = 0, data: dict[str, Any] | None = None) -> AgentEvent:
        """Record an event and push it to all live SSE subscribers."""
        event = AgentEvent(
            event_id=len(self.events) + 1,
            run_id=self.run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            step=step,
            type=event_type,
            data=data or {},
        )
        self.events.append(event)
        for queue in self._subscribers:
            queue.put_nowait(event)
        return event

    def close_streams(self) -> None:
        """Signal end-of-stream to all SSE subscribers."""
        for queue in self._subscribers:
            queue.put_nowait(None)

    def request_deadline_update(self, new_days: int) -> None:
        """Queue a mid-run deadline update to be consumed at the next safe boundary."""
        self._pending_deadline_days = new_days

    def consume_pending_deadline(self) -> int | None:
        """Return and clear any queued deadline update."""
        pending = self._pending_deadline_days
        self._pending_deadline_days = None
        return pending

    def get_partial_deliverables(self) -> dict[str, str] | None:
        """Return any complete or partial deliverables collected before failure."""
        if self.deliverables is not None:
            return self.deliverables.model_dump()
        if self.partial_outputs:
            return dict(self.partial_outputs)
        return None

    def set_approval(self, *, approved: bool, feedback: str = "") -> None:
        """Record user approval/rejection and unblock waiting runs."""
        self.approval_feedback = feedback
        self.status = "approved" if approved else "rejected"
        self.emit(
            "approved" if approved else "rejected",
            step=len(self.events),
            data={"approved": approved, "feedback": feedback},
        )
        self._approval_event.set()


def build_tool_declarations() -> types.Tool:
    """Build Gemini FunctionDeclarations for research, output persistence, and finish."""
    declarations = [
        types.FunctionDeclaration(
            name="search_web",
            description=(
                "Search the public web for company information, product news, engineering blog, "
                "tech stack, or interview details."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string (1-500 characters).",
                    }
                },
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="read_page",
            description=(
                "Fetch and extract readable text from a public http(s) URL such as the job posting "
                "or a search result page."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Public http:// or https:// URL to read.",
                    }
                },
                "required": ["url"],
            },
        ),
        types.FunctionDeclaration(
            name="save_output",
            description=(
                "Save a drafted deliverable artifact (e.g. company_brief.md, resume_summary.md, "
                "cover_email.md, prep_plan.md) to disk."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Safe filename like 'company_brief.md'.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Markdown or text content to save.",
                    },
                },
                "required": ["name", "text"],
            },
        ),
        types.FunctionDeclaration(
            name="finish",
            description=(
                "Call this when all research is done and all four deliverables are complete. "
                "Ends the autonomous tool loop."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "company_brief": {
                        "type": "string",
                        "description": "Concise, factual brief on the company, role, and stack.",
                    },
                    "tailored_resume_summary": {
                        "type": "string",
                        "description": "Tailored resume summary aligned to the job without inventing experience.",
                    },
                    "cover_email_draft": {
                        "type": "string",
                        "description": "Personalized cover email draft referencing company and candidate fit.",
                    },
                    "prep_plan": {
                        "type": "string",
                        "description": "Structured day-by-day preparation plan matching the current deadline days.",
                    },
                },
                "required": [
                    "company_brief",
                    "tailored_resume_summary",
                    "cover_email_draft",
                    "prep_plan",
                ],
            },
        ),
    ]
    return types.Tool(function_declarations=declarations)


def _extract_text_from_response(response: Any) -> str:
    """Safely extract plain text parts from a Gemini response without raising."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return (getattr(response, "text", None) or "").strip()
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    texts: list[str] = []
    for part in parts:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return "\n".join(texts).strip()


def _parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON from model output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def _summarize_tool_result(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact, log-safe summary of a tool result for SSE events."""
    if "error" in result:
        return {"tool": tool_name, "error": result["error"]}
    if tool_name == "read_page":
        content = str(result.get("content", ""))
        return {
            "url": result.get("url", ""),
            "title": result.get("title", ""),
            "bytes_read": result.get("bytes_read", 0),
            "truncated": result.get("truncated", False),
            "preview": content[:300],
        }
    if tool_name == "search_web":
        items = result.get("results", [])
        return {
            "query": result.get("query", ""),
            "result_count": len(items),
            "top_titles": [r.get("title", "") for r in items[:3]],
        }
    if tool_name == "save_output":
        return {
            "saved": result.get("saved", False),
            "name": result.get("name", ""),
            "bytes": result.get("bytes", 0),
        }
    return result


_OUTPUT_FIELD_MAP = {
    "company_brief.md": "company_brief",
    "tailored_resume_summary.md": "tailored_resume_summary",
    "cover_email_draft.md": "cover_email_draft",
    "prep_plan.md": "prep_plan",
}


def _extract_status_code(exc: BaseException) -> int | None:
    """Extract an HTTP status code from Gemini or HTTP exceptions if present."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def _is_timeout_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a network or operation timeout."""
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return True
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return "timeout" in name or "timed out" in message or "deadline_exceeded" in message


def _is_retryable_error(exc: BaseException) -> bool:
    """Retry only on 429, 500, 503 status codes or timeouts."""
    status_code = _extract_status_code(exc)
    if status_code in RETRYABLE_STATUS_CODES:
        return True
    return _is_timeout_error(exc)


def _describe_error_reason(exc: BaseException) -> str:
    """Format a concise non-secret error reason for trace events."""
    status_code = _extract_status_code(exc)
    if status_code is not None:
        return f"HTTP {status_code}"
    if _is_timeout_error(exc):
        return "Timeout"
    return type(exc).__name__


class PlacementAgent:
    """Autonomous multi-step job application agent using Gemini function calling."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        jitter_fn: Callable[[float], float] | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._client = client
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._jitter_fn = jitter_fn or (lambda base: base * random.uniform(0.8, 1.2))
        self._tool = build_tool_declarations()

    def _get_client(self) -> Any:
        """Lazily initialize the Gemini SDK client using env var credentials."""
        if self._client is None:
            api_key = get_gemini_api_key()
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=25_000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._client

    async def _call_with_retry(
        self,
        contents: Any,
        config: Any,
        *,
        session: RunSession | None = None,
        step: int = 0,
    ) -> Any:
        """Call Gemini with up to 4 retries (1s/2s/4s + jitter) and single fallback model."""
        client = self._get_client()
        primary_model = (session.active_model if session else None) or self.settings.model_primary
        last_exc: BaseException | None = None

        for attempt in range(1, RETRY_MAX_ATTEMPTS + 1):
            try:
                return await asyncio.to_thread(
                    client.models.generate_content,
                    model=primary_model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:  # noqa: BLE001 - inspect status code for retry/fallback
                last_exc = exc
                if not _is_retryable_error(exc):
                    break
                if attempt >= RETRY_MAX_ATTEMPTS:
                    break

                base_delay = RETRY_BASE_DELAYS[attempt - 1]
                delay = max(0.0, float(self._jitter_fn(base_delay)))
                reason = _describe_error_reason(exc)
                if session is not None:
                    session.emit(
                        "retry",
                        step=step,
                        data={
                            "model": primary_model,
                            "attempt": attempt,
                            "max_attempts": RETRY_MAX_ATTEMPTS,
                            "delay_seconds": round(delay, 2),
                            "reason": reason,
                            "message": (
                                f"Model busy ({reason}), retrying in {round(delay)}s "
                                f"(attempt {attempt}/{RETRY_MAX_ATTEMPTS})"
                            ),
                        },
                    )
                await self._sleep_fn(delay)

        assert last_exc is not None
        fallback = self.settings.model_fallback
        status_code = _extract_status_code(last_exc)
        can_fallback = bool(fallback and fallback != primary_model) and (
            _is_retryable_error(last_exc)
            or status_code in {502, 504}
            or isinstance(last_exc, genai_errors.ServerError)
        )
        if not can_fallback:
            raise last_exc

        reason = _describe_error_reason(last_exc)
        logger.warning(
            "Model %s failed (%s); falling back to %s",
            primary_model,
            reason,
            fallback,
        )
        if session is not None:
            session.active_model = fallback
            session.emit(
                "fallback",
                step=step,
                data={
                    "from_model": primary_model,
                    "to_model": fallback,
                    "reason": reason,
                    "message": (
                        f"Primary model {primary_model} failed ({reason}); "
                        f"falling back to {fallback}"
                    ),
                },
            )
        return await asyncio.to_thread(
            client.models.generate_content,
            model=fallback,
            contents=contents,
            config=config,
        )

    def _system_instruction(self, deadline_days: int) -> str:
        """Construct the autonomous agent's system instruction."""
        return (
            "You are Placement Autopilot, an autonomous career and interview preparation agent.\n"
            "Goal: given a job posting URL and the candidate's resume text, research the role and "
            "company using the provided tools, save key outputs, and call finish() with:\n"
            "1. company_brief\n"
            "2. tailored_resume_summary (strictly grounded in the candidate's actual resume; never invent facts)\n"
            "3. cover_email_draft\n"
            f"4. prep_plan (structured day-by-day plan covering exactly {deadline_days} days)\n\n"
            "Rules:\n"
            "- First read the job posting URL with read_page(url).\n"
            "- If a tool returns an error (e.g., HTTP 403/404/502 or timeout), adapt by trying search_web or another public URL.\n"
            f"- Cap search_web to at most {self.settings.max_search_calls} calls per run.\n"
            "- If search_web returns 0 results, rephrase the query once with simpler terms; "
            "if it still returns 0 results, stop searching and proceed using the job page text.\n"
            "- Optionally save drafts using save_output(name, text).\n"
            "- Complete efficiently within at most "
            f"{self.settings.max_steps} steps by calling finish(...).\n"
            "- If a mid-run deadline update arrives, immediately adapt prep_plan to the new day count."
        )

    def _execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        run_output_dir: Path,
    ) -> dict[str, Any]:
        """Run a declared non-finish tool safely, returning errors as structured dicts."""
        try:
            if name == "search_web":
                return search_web(
                    str(args.get("query", "")),
                    timeout=self.settings.http_timeout_seconds,
                    max_bytes=self.settings.max_page_bytes,
                )
            if name == "read_page":
                return read_page(
                    str(args.get("url", "")),
                    timeout=self.settings.http_timeout_seconds,
                    max_bytes=self.settings.max_page_bytes,
                    max_chars=self.settings.max_page_text_chars,
                )
            if name == "save_output":
                return save_output(
                    str(args.get("name", "")),
                    str(args.get("text", "")),
                    output_dir=run_output_dir,
                )
            return {"error": f"Unknown tool '{name}'."}
        except Exception as exc:  # noqa: BLE001 - return clean error to LLM loop
            return {"error": str(exc)}

    async def _generate_step(
        self,
        contents: list[Any],
        deadline_days: int,
        *,
        session: RunSession | None = None,
        step: int = 0,
    ) -> Any:
        """Invoke Gemini with manual function calling enabled."""
        config = types.GenerateContentConfig(
            system_instruction=self._system_instruction(deadline_days),
            tools=[self._tool],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.3,
        )
        return await self._call_with_retry(contents, config, session=session, step=step)

    async def _generate_json(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
        session: RunSession | None = None,
        step: int = 0,
    ) -> dict[str, Any]:
        """Run a single Gemini call expecting a JSON response."""
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=temperature,
        )
        response = await self._call_with_retry(prompt, config, session=session, step=step)
        raw_text = _extract_text_from_response(response)
        return _parse_json_payload(raw_text)

    async def _synthesize_at_limit(
        self,
        contents: list[Any],
        deadline_days: int,
        *,
        session: RunSession | None = None,
        step: int = 0,
    ) -> Deliverables:
        """Synthesize structured deliverables if max steps are reached before finish()."""
        prompt_text = (
            f"Maximum research steps reached. Based strictly on the gathered context above, "
            f"return a JSON object with keys: company_brief, tailored_resume_summary, "
            f"cover_email_draft, prep_plan (covering {deadline_days} days)."
        )
        synthesis_contents = list(contents) + [
            types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])
        ]
        response = await self._call_with_retry(
            synthesis_contents,
            types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
            session=session,
            step=step,
        )
        data = _parse_json_payload(_extract_text_from_response(response))
        return Deliverables(**data)

    async def _evaluate_with_critic(
        self,
        deliverables: Deliverables,
        *,
        job_url: str,
        resume_text: str,
        deadline_days: int,
        session: RunSession | None = None,
        step: int = 0,
    ) -> CriticResult:
        """Score the drafted deliverables 1-10 and list specific weaknesses."""
        prompt = (
            "You are a strict hiring manager and career coach evaluating a job application package.\n"
            f"Job URL: {job_url}\n"
            f"Target prep plan duration: {deadline_days} days\n\n"
            f"Candidate Resume:\n{resume_text[:4000]}\n\n"
            f"Drafted Deliverables:\n{deliverables.model_dump_json(indent=2)}\n\n"
            "Score the overall package from 1 to 10 (integer) and list concrete weaknesses.\n"
            "Check especially: factual alignment with the resume (no fabricated claims), "
            "specificity of the company brief and cover email, and whether the prep plan matches "
            f"exactly {deadline_days} days.\n"
            'Return JSON: {"score": <int 1-10>, "weaknesses": [<string>, ...]}'
        )
        payload = await self._generate_json(prompt, temperature=0.1, session=session, step=step)
        raw_score = int(payload.get("score", 5))
        score = max(1, min(10, raw_score))
        weaknesses = [str(w).strip() for w in payload.get("weaknesses", []) if str(w).strip()]
        return CriticResult(
            score=score,
            weaknesses=weaknesses,
            passed=score >= self.settings.critic_pass_threshold,
        )

    async def _revise_deliverables(
        self,
        deliverables: Deliverables,
        critic: CriticResult,
        *,
        resume_text: str,
        deadline_days: int,
        session: RunSession | None = None,
        step: int = 0,
    ) -> Deliverables:
        """Revise deliverables once to address the critic's weaknesses."""
        prompt = (
            "Revise the following job application deliverables to resolve every weakness listed "
            "by the critic while staying strictly truthful to the candidate's resume.\n\n"
            f"Target prep plan duration: {deadline_days} days\n"
            f"Candidate Resume:\n{resume_text[:4000]}\n\n"
            f"Critic Score: {critic.score}/10\n"
            f"Critic Weaknesses:\n" + "\n".join(f"- {w}" for w in critic.weaknesses) + "\n\n"
            f"Current Deliverables:\n{deliverables.model_dump_json(indent=2)}\n\n"
            "Return JSON with exact keys: company_brief, tailored_resume_summary, "
            "cover_email_draft, prep_plan."
        )
        payload = await self._generate_json(prompt, temperature=0.3, session=session, step=step)
        return Deliverables(**payload)

    async def _replan_prep_plan(
        self,
        deliverables: Deliverables,
        *,
        new_deadline_days: int,
        job_url: str,
        session: RunSession | None = None,
        step: int = 0,
    ) -> str:
        """Re-plan only the prep_plan to fit ``new_deadline_days``."""
        prompt = (
            f"The interview/application deadline has changed to {new_deadline_days} days.\n"
            f"Job URL: {job_url}\n"
            f"Company Brief:\n{deliverables.company_brief}\n\n"
            f"Previous Prep Plan:\n{deliverables.prep_plan}\n\n"
            f"Produce an updated, actionable day-by-day preparation plan covering exactly "
            f"{new_deadline_days} days (Day 1 through Day {new_deadline_days}).\n"
            'Return JSON: {"prep_plan": "<markdown text>"}'
        )
        payload = await self._generate_json(prompt, temperature=0.3, session=session, step=step)
        updated = str(payload.get("prep_plan", "")).strip()
        if not updated:
            raise ValueError("Model returned an empty prep_plan during re-plan.")
        return updated

    def _persist_deliverables(self, deliverables: Deliverables, run_output_dir: Path) -> None:
        """Persist final deliverables to the run's output directory."""
        files = {
            "company_brief.md": deliverables.company_brief,
            "tailored_resume_summary.md": deliverables.tailored_resume_summary,
            "cover_email_draft.md": deliverables.cover_email_draft,
            "prep_plan.md": deliverables.prep_plan,
        }
        for filename, content in files.items():
            save_output(filename, content, output_dir=run_output_dir)

    async def update_deadline(self, session: RunSession, new_days: int) -> dict[str, Any]:
        """Apply a deadline change either mid-run or post-draft."""
        async with session._lock:
            if session.status in {"pending", "running"} and session.deliverables is None:
                session.deadline_days = new_days
                session.request_deadline_update(new_days)
                session.emit(
                    "replan",
                    step=len(session.events),
                    data={
                        "phase": "queued_mid_run",
                        "new_deadline_days": new_days,
                        "message": f"Deadline updated to {new_days} days; agent will re-plan on next step.",
                    },
                )
                return {
                    "run_id": session.run_id,
                    "deadline_days": new_days,
                    "status": session.status,
                    "replan_mode": "mid_run",
                }

            if session.deliverables is None:
                raise RuntimeError("Cannot re-plan a failed run with no deliverables.")

            session.deadline_days = new_days
            updated_plan = await self._replan_prep_plan(
                session.deliverables,
                new_deadline_days=new_days,
                job_url=session.job_url,
                session=session,
                step=len(session.events),
            )
            session.deliverables = session.deliverables.model_copy(update={"prep_plan": updated_plan})
            run_output_dir = self.settings.output_dir / session.run_id
            save_output("prep_plan.md", updated_plan, output_dir=run_output_dir)
            session.emit(
                "replan",
                step=len(session.events),
                data={
                    "phase": "post_draft",
                    "new_deadline_days": new_days,
                    "prep_plan": updated_plan,
                },
            )
            return {
                "run_id": session.run_id,
                "deadline_days": new_days,
                "status": session.status,
                "replan_mode": "post_draft",
                "prep_plan": updated_plan,
            }

    async def run(self, session: RunSession) -> Deliverables:
        """Execute the full autonomous loop, critic evaluation, and optional revision."""
        session.status = "running"
        run_output_dir = self.settings.output_dir / session.run_id
        session.emit(
            "run_started",
            step=0,
            data={
                "job_url": session.job_url,
                "deadline_days": session.deadline_days,
                "model": self.settings.gemini_model,
            },
        )
        session.emit(
            "plan",
            step=0,
            data={
                "message": (
                    f"1. Read job posting ({session.job_url}); "
                    "2. Research company context; "
                    "3. Draft brief, resume summary, cover email, and "
                    f"{session.deadline_days}-day prep plan; "
                    "4. Critique and revise if score < 7."
                )
            },
        )

        initial_prompt = (
            f"Job Posting URL: {session.job_url}\n"
            f"Prep Plan Deadline: {session.deadline_days} days\n\n"
            f"Candidate Resume:\n{session.resume_text}\n\n"
            "Begin researching and preparing the application package."
        )
        contents: list[Any] = [
            types.Content(role="user", parts=[types.Part.from_text(text=initial_prompt)])
        ]

        deliverables: Deliverables | None = None
        search_calls = 0
        empty_search_calls = 0
        search_disabled = False

        try:
            for step in range(1, self.settings.max_steps + 1):
                pending_days = session.consume_pending_deadline()
                if pending_days is not None:
                    session.deadline_days = pending_days
                    session.emit(
                        "replan",
                        step=step,
                        data={
                            "phase": "mid_run",
                            "new_deadline_days": pending_days,
                            "message": f"Injected deadline update ({pending_days} days) into agent loop.",
                        },
                    )
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=(
                                        f"DEADLINE UPDATE: The deadline changed to {pending_days} days. "
                                        f"Re-plan the prep_plan so it covers exactly {pending_days} days."
                                    )
                                )
                            ],
                        )
                    )

                response = await self._generate_step(
                    contents,
                    session.deadline_days,
                    session=session,
                    step=step,
                )
                thought_text = _extract_text_from_response(response)
                if thought_text:
                    session.emit("plan", step=step, data={"message": thought_text})

                candidates = getattr(response, "candidates", None) or []
                if candidates and getattr(candidates[0], "content", None) is not None:
                    contents.append(candidates[0].content)

                function_calls = getattr(response, "function_calls", None) or []
                if not function_calls:
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text="Use a tool or call finish(...) with all 4 deliverables when ready."
                                )
                            ],
                        )
                    )
                    continue

                tool_response_parts: list[types.Part] = []
                finished = False
                for fc in function_calls:
                    fc_name = str(getattr(fc, "name", ""))
                    fc_args = dict(getattr(fc, "args", None) or {})
                    session.emit(
                        "tool_call",
                        step=step,
                        data={"tool": fc_name, "args": fc_args},
                    )

                    if fc_name == "finish":
                        deliverables = Deliverables(
                            company_brief=str(fc_args.get("company_brief", "")),
                            tailored_resume_summary=str(fc_args.get("tailored_resume_summary", "")),
                            cover_email_draft=str(fc_args.get("cover_email_draft", "")),
                            prep_plan=str(fc_args.get("prep_plan", "")),
                        )
                        session.emit(
                            "tool_result",
                            step=step,
                            data={"tool": "finish", "result": {"accepted": True}},
                        )
                        finished = True
                        break

                    if fc_name == "search_web":
                        if search_disabled or search_calls >= self.settings.max_search_calls:
                            result = {
                                "query": str(fc_args.get("query", "")),
                                "results": [],
                                "search_blocked": True,
                                "note": (
                                    "Search cap reached or rephrased search already returned 0 results. "
                                    "Proceed using the job page text and context already gathered, then call finish()."
                                ),
                            }
                        else:
                            search_calls += 1
                            result = await asyncio.to_thread(
                                self._execute_tool,
                                fc_name,
                                fc_args,
                                run_output_dir=run_output_dir,
                            )
                            if "error" not in result:
                                items = result.get("results", [])
                                if len(items) == 0:
                                    empty_search_calls += 1
                                    if empty_search_calls == 1:
                                        result["note"] = (
                                            "Search returned 0 results. Rephrase the query once with simpler, "
                                            "broader terms, or continue using the job page text."
                                        )
                                    else:
                                        search_disabled = True
                                        result["note"] = (
                                            "Rephrased search also returned 0 results. Do not search again; "
                                            "continue drafting with the job page text you already have and call finish()."
                                        )
                                else:
                                    empty_search_calls = 0
                    else:
                        result = await asyncio.to_thread(
                            self._execute_tool,
                            fc_name,
                            fc_args,
                            run_output_dir=run_output_dir,
                        )
                        if fc_name == "save_output" and result.get("saved"):
                            saved_name = str(result.get("name", ""))
                            field_name = _OUTPUT_FIELD_MAP.get(saved_name)
                            if field_name:
                                session.partial_outputs[field_name] = str(fc_args.get("text", ""))
                    session.emit(
                        "tool_result",
                        step=step,
                        data={"tool": fc_name, "result": _summarize_tool_result(fc_name, result)},
                    )
                    tool_response_parts.append(
                        types.Part.from_function_response(
                            name=fc_name,
                            response={"result": result},
                        )
                    )

                if finished:
                    break

                if tool_response_parts:
                    contents.append(types.Content(role="user", parts=tool_response_parts))

            forced = False
            if deliverables is None:
                forced = True
                deliverables = await self._synthesize_at_limit(
                    contents,
                    session.deadline_days,
                    session=session,
                    step=self.settings.max_steps,
                )

            session.deliverables = deliverables
            session.emit(
                "draft_completed",
                step=self.settings.max_steps if forced else len(session.events),
                data={
                    "forced_at_max_steps": forced,
                    "deliverables": deliverables.model_dump(),
                },
            )

            # Critic evaluation + at most one revision if score < threshold.
            critic = await self._evaluate_with_critic(
                deliverables,
                job_url=session.job_url,
                resume_text=session.resume_text,
                deadline_days=session.deadline_days,
                session=session,
                step=len(session.events),
            )
            session.critic = critic
            session.emit(
                "critic_score",
                step=len(session.events),
                data=critic.model_dump(),
            )

            if critic.score < self.settings.critic_pass_threshold:
                revised = await self._revise_deliverables(
                    deliverables,
                    critic,
                    resume_text=session.resume_text,
                    deadline_days=session.deadline_days,
                    session=session,
                    step=len(session.events),
                )
                deliverables = revised
                session.deliverables = deliverables
                session.revised = True
                session.emit(
                    "revision",
                    step=len(session.events),
                    data={
                        "previous_score": critic.score,
                        "weaknesses_addressed": critic.weaknesses,
                        "deliverables": deliverables.model_dump(),
                    },
                )
                revised_critic = await self._evaluate_with_critic(
                    deliverables,
                    job_url=session.job_url,
                    resume_text=session.resume_text,
                    deadline_days=session.deadline_days,
                    session=session,
                    step=len(session.events),
                )
                session.critic = revised_critic
                session.emit(
                    "critic_score",
                    step=len(session.events),
                    data={
                        **revised_critic.model_dump(),
                        "after_revision": True,
                        "previous_score": critic.score,
                    },
                )

            # Handle any deadline update that arrived while finish/critic/revision ran.
            late_days = session.consume_pending_deadline()
            if late_days is not None:
                session.deadline_days = late_days
                updated_plan = await self._replan_prep_plan(
                    deliverables,
                    new_deadline_days=late_days,
                    job_url=session.job_url,
                    session=session,
                    step=len(session.events),
                )
                deliverables = deliverables.model_copy(update={"prep_plan": updated_plan})
                session.deliverables = deliverables
                session.emit(
                    "replan",
                    step=len(session.events),
                    data={
                        "phase": "post_draft",
                        "new_deadline_days": late_days,
                        "prep_plan": updated_plan,
                    },
                )

            await asyncio.to_thread(self._persist_deliverables, deliverables, run_output_dir)

            if session.require_approval:
                session.status = "awaiting_approval"
                session.emit(
                    "awaiting_approval",
                    step=len(session.events),
                    data={"deliverables": deliverables.model_dump()},
                )
                await session._approval_event.wait()
            else:
                session.status = "completed"

            session.emit(
                "run_completed",
                step=len(session.events),
                data={
                    "status": session.status,
                    "revised": session.revised,
                    "critic": session.critic.model_dump() if session.critic else None,
                    "deliverables": deliverables.model_dump(),
                },
            )
            return deliverables
        except Exception as exc:  # noqa: BLE001
            session.status = "failed"
            session.error = str(exc)
            logger.exception("Agent run %s failed", session.run_id)
            error_data: dict[str, Any] = {"error": str(exc)}
            partial = session.get_partial_deliverables()
            if partial:
                error_data["partial_deliverables"] = partial
            session.emit("error", step=len(session.events), data=error_data)
            raise
        finally:
            session.close_streams()


class RunManager:
    """In-memory registry coordinating active and completed agent runs."""

    def __init__(self, agent: PlacementAgent | None = None) -> None:
        self.agent = agent or PlacementAgent()
        self.runs: dict[str, RunSession] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def create_run(
        self,
        *,
        job_url: str,
        resume_text: str,
        deadline_days: int = DEFAULT_DEADLINE_DAYS,
        require_approval: bool = False,
    ) -> RunSession:
        """Create and register a new RunSession."""
        run_id = uuid.uuid4().hex
        session = RunSession(
            run_id=run_id,
            job_url=job_url,
            resume_text=resume_text,
            deadline_days=deadline_days,
            require_approval=require_approval,
        )
        self.runs[run_id] = session
        return session

    def start_run(self, session: RunSession) -> asyncio.Task[Any]:
        """Launch the run asynchronously in the background."""
        task = asyncio.create_task(self.agent.run(session))
        self._tasks[session.run_id] = task
        return task

    def get_run(self, run_id: str) -> RunSession | None:
        """Retrieve a RunSession by ID."""
        return self.runs.get(run_id)
