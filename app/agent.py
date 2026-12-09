"""Stateless autonomous Placement Autopilot agent powered by Gemini function calling."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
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
    DEFAULT_DEADLINE_DAYS,
    RETRY_BASE_DELAYS,
    RETRY_MAX_ATTEMPTS,
    RETRYABLE_STATUS_CODES,
    Settings,
    get_gemini_api_key,
)
from app.tools import read_page, save_output, search_web

logger = logging.getLogger("placement_autopilot.agent")

_OUTPUT_FIELD_MAP = {
    "company_brief.md": "company_brief",
    "tailored_resume_summary.md": "tailored_resume_summary",
    "cover_email_draft.md": "cover_email_draft",
    "prep_plan.md": "prep_plan",
}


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
    """Ephemeral per-request state and SSE queue for a single stateless run."""

    def __init__(
        self,
        *,
        job_url: str,
        resume_text: str = "",
        job_description: str = "",
        deadline_days: int = DEFAULT_DEADLINE_DAYS,
        run_id: str | None = None,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex
        self.job_url = job_url
        self.resume_text = resume_text
        self.job_description = job_description.strip()
        self.deadline_days = deadline_days
        self.status: str = "pending"
        self.events: list[AgentEvent] = []
        self.deliverables: Deliverables | None = None
        self.critic: CriticResult | None = None
        self.revised: bool = False
        self.error: str | None = None
        self.active_model: str | None = None
        self.partial_outputs: dict[str, str] = {}
        self.queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

    def emit(
        self,
        event_type: str,
        *,
        step: int = 0,
        data: dict[str, Any] | None = None,
    ) -> AgentEvent:
        """Record an event and push it immediately to the SSE queue."""
        event = AgentEvent(
            event_id=len(self.events) + 1,
            run_id=self.run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            step=step,
            type=event_type,
            data=data or {},
        )
        self.events.append(event)
        self.queue.put_nowait(event)
        return event

    def close_stream(self) -> None:
        """Push end-of-stream sentinel onto the SSE queue."""
        self.queue.put_nowait(None)

    def get_partial_deliverables(self) -> dict[str, str] | None:
        """Return any complete or partial deliverables collected before failure."""
        if self.deliverables is not None:
            return self.deliverables.model_dump()
        if self.partial_outputs:
            return dict(self.partial_outputs)
        return None


def build_tool_declarations() -> types.Tool:
    """Build Gemini FunctionDeclarations for research, output persistence, and finish."""
    declarations = [
        types.FunctionDeclaration(
            name="search_web",
            description=(
                "Search the public web for company information, product news, engineering blog, "
                "or tech stack details."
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
                "or a company page."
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
            description="Optionally save a research note or intermediate draft to disk.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Safe filename like 'notes.md'.",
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
                "Call this as soon as you have read the job posting and gathered enough context "
                "to draft the deliverables. Ends the research loop."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "research_notes": {
                        "type": "string",
                        "description": "Concise summary of key findings from the job posting and search.",
                    }
                },
                "required": ["research_notes"],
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
    """Stateless autonomous job application agent optimized for serverless SSE."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        jitter_fn: Callable[[float], float] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._client = client
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._jitter_fn = jitter_fn or (lambda base: base * random.uniform(0.8, 1.2))
        self._clock_fn = clock_fn or time.monotonic
        self._tool = build_tool_declarations()

    def _get_client(self) -> Any:
        """Lazily initialize the Gemini SDK client using env var credentials."""
        if self._client is None:
            api_key = get_gemini_api_key()
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=20_000,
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

    def _research_system_instruction(self, deadline_days: int) -> str:
        """Construct the concise research-loop system instruction."""
        return (
            "You are Placement Autopilot, a fast autonomous job research agent.\n"
            "Goal: read the job posting URL, gather any key company context, and call finish(research_notes) quickly.\n"
            "Rules:\n"
            "- First read the job posting URL with read_page(url).\n"
            "- If a tool fails (e.g. HTTP 403/404/502 or timeout), adapt using search_web or finish with available details.\n"
            f"- Cap search_web to at most {self.settings.max_search_calls} calls total.\n"
            "- If search_web returns 0 results, rephrase once with simpler terms; if still 0, stop searching and call finish().\n"
            "- Do NOT draft full deliverables inside tool calls; as soon as research is done (within "
            f"{self.settings.max_steps} steps), call finish(research_notes) so deliverables can be generated in one step.\n"
            f"- Target prep plan duration: {deadline_days} days."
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
            system_instruction=self._research_system_instruction(deadline_days),
            tools=[self._tool],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )
        return await self._call_with_retry(contents, config, session=session, step=step)

    async def _generate_json(
        self,
        prompt: Any,
        *,
        temperature: float = 0.2,
        response_schema: Any | None = None,
        session: RunSession | None = None,
        step: int = 0,
    ) -> dict[str, Any]:
        """Run a single Gemini call expecting a JSON response."""
        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": temperature,
        }
        if response_schema is not None:
            config_kwargs["response_schema"] = response_schema
        config = types.GenerateContentConfig(**config_kwargs)
        response = await self._call_with_retry(prompt, config, session=session, step=step)
        raw_text = _extract_text_from_response(response)
        return _parse_json_payload(raw_text)

    async def _draft_deliverables(
        self,
        *,
        job_url: str,
        resume_text: str,
        deadline_days: int,
        research_notes: str,
        gathered_context: list[str],
        job_details_available: bool = True,
        session: RunSession | None = None,
        step: int = 0,
    ) -> Deliverables:
        """Generate all four deliverables in a single structured-JSON model call."""
        context_block = "\n\n".join(gathered_context)[:10_000]
        honesty_rule = ""
        if not job_details_available:
            honesty_rule = (
                "\nCRITICAL HONESTY RULE: The job details could not be read from the URL and no "
                "job description text was provided. Clearly state in company_brief that the job "
                "details could not be read, and DO NOT invent any company facts, products, or "
                "job requirements.\n"
            )
        prompt = (
            "Generate the complete job application package in a single JSON object.\n"
            f"Job Posting URL: {job_url}\n"
            f"Prep Plan Duration: {deadline_days} days (Day 1 through Day {deadline_days})\n"
            f"{honesty_rule}\n"
            f"Candidate Resume (use strictly factual skills/experience; never invent facts):\n"
            f"{resume_text}\n\n"
            f"Research Notes:\n{research_notes[:3000]}\n\n"
            f"Gathered Page/Search Context:\n{context_block}\n\n"
            "Return JSON with exact keys:\n"
            "- company_brief: concise markdown brief on company, role, and stack\n"
            "- tailored_resume_summary: tailored markdown summary grounded in candidate resume\n"
            "- cover_email_draft: personalized outreach email draft\n"
            f"- prep_plan: actionable markdown prep schedule covering Day 1 through Day {deadline_days}"
        )
        data = await self._generate_json(
            prompt,
            temperature=0.3,
            response_schema=Deliverables,
            session=session,
            step=step,
        )
        deliverables = Deliverables(**data)
        if not job_details_available:
            brief_lower = deliverables.company_brief.lower()
            if "could not be read" not in brief_lower and "unavailable" not in brief_lower:
                notice = (
                    "Note: Job details could not be read from the provided URL, and no job "
                    "description text was pasted. No company facts were invented.\n\n"
                )
                deliverables = deliverables.model_copy(
                    update={"company_brief": notice + deliverables.company_brief}
                )
        return deliverables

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
            "You are a strict hiring manager evaluating a job application package.\n"
            f"Job URL: {job_url}\n"
            f"Target prep plan duration: {deadline_days} days\n\n"
            f"Candidate Resume:\n{resume_text[:4000]}\n\n"
            f"Drafted Deliverables:\n{deliverables.model_dump_json(indent=2)}\n\n"
            "Score the overall package from 1 to 10 (integer) and list concrete weaknesses.\n"
            "Check factual alignment with the resume, specificity, and exact "
            f"{deadline_days}-day prep plan.\n"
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
            "Critic Weaknesses:\n" + "\n".join(f"- {w}" for w in critic.weaknesses) + "\n\n"
            f"Current Deliverables:\n{deliverables.model_dump_json(indent=2)}\n\n"
            "Return JSON with exact keys: company_brief, tailored_resume_summary, "
            "cover_email_draft, prep_plan."
        )
        payload = await self._generate_json(
            prompt,
            temperature=0.3,
            response_schema=Deliverables,
            session=session,
            step=step,
        )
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

    async def replan_stream(
        self,
        session: RunSession,
        current_deliverables: Deliverables,
    ) -> Deliverables:
        """Statelessly re-plan the prep_plan for a new deadline and emit SSE events."""
        session.status = "running"
        session.deliverables = current_deliverables
        session.emit(
            "plan",
            step=0,
            data={
                "message": (
                    f"Re-planning preparation schedule to {session.deadline_days} days "
                    f"using {self.settings.model_primary}."
                )
            },
        )
        try:
            updated_plan = await self._replan_prep_plan(
                current_deliverables,
                new_deadline_days=session.deadline_days,
                job_url=session.job_url,
                session=session,
                step=1,
            )
            updated = current_deliverables.model_copy(update={"prep_plan": updated_plan})
            session.deliverables = updated
            session.status = "completed"
            session.emit(
                "replan",
                step=1,
                data={
                    "phase": "stateless",
                    "new_deadline_days": session.deadline_days,
                    "prep_plan": updated_plan,
                    "deliverables": updated.model_dump(),
                },
            )
            session.emit(
                "run_completed",
                step=len(session.events),
                data={
                    "status": session.status,
                    "deliverables": updated.model_dump(),
                },
            )
            return updated
        except Exception as exc:  # noqa: BLE001
            session.status = "failed"
            session.error = str(exc)
            logger.exception("Stateless replan %s failed", session.run_id)
            session.emit(
                "error",
                step=len(session.events),
                data={"error": str(exc), "partial_deliverables": current_deliverables.model_dump()},
            )
            raise
        finally:
            session.close_stream()

    async def run(self, session: RunSession) -> Deliverables:
        """Execute research, single-call structured drafting, critic/revision, and 35s cutoff."""
        started_at = self._clock_fn()
        session.status = "running"
        run_output_dir = self.settings.output_dir / session.run_id

        def _budget_exceeded() -> bool:
            return (self._clock_fn() - started_at) >= self.settings.time_budget_seconds

        session.emit(
            "run_started",
            step=0,
            data={
                "job_url": session.job_url,
                "deadline_days": session.deadline_days,
                "model": self.settings.model_primary,
            },
        )
        session.emit(
            "plan",
            step=0,
            data={
                "message": (
                    f"1. Read job posting ({session.job_url}); "
                    f"2. Run up to {self.settings.max_search_calls} web searches; "
                    "3. Draft all 4 deliverables in one structured JSON call; "
                    "4. Critique and revise once if score < 7."
                )
            },
        )

        has_pasted_jd = bool(session.job_description)
        jd_note = (
            "\nOptional Pasted Job Description is available as fallback if read_page fails.\n"
            if has_pasted_jd
            else ""
        )
        initial_prompt = (
            f"Job Posting URL: {session.job_url}\n"
            f"Prep Plan Deadline: {session.deadline_days} days\n"
            f"{jd_note}\n"
            f"Candidate Resume:\n{session.resume_text}\n\n"
            "Start by calling read_page on the job posting URL, then optionally search_web, "
            "and call finish(research_notes) as soon as you have enough context."
        )
        contents: list[Any] = [
            types.Content(role="user", parts=[types.Part.from_text(text=initial_prompt)])
        ]

        gathered_context: list[str] = []
        if has_pasted_jd:
            gathered_context.append(f"Pasted Job Description:\n{session.job_description}")
        research_notes = ""
        search_calls = 0
        empty_search_calls = 0
        search_disabled = False
        time_budget_hit = False
        page_read_ok = False
        page_read_failed = False
        unavailable_noted = False

        try:
            for step in range(1, self.settings.max_steps + 1):
                if _budget_exceeded():
                    time_budget_hit = True
                    session.emit(
                        "plan",
                        step=step,
                        data={
                            "time_budget_reached": True,
                            "message": (
                                f"Time budget ({int(self.settings.time_budget_seconds)}s) reached; "
                                "stopping research and generating best draft."
                            ),
                        },
                    )
                    break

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
                                    text="Call a tool or call finish(research_notes) when ready."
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
                        research_notes = str(fc_args.get("research_notes", "")).strip()
                        session.emit(
                            "tool_result",
                            step=step,
                            data={"tool": "finish", "result": {"accepted": True}},
                        )
                        finished = True
                        break

                    if fc_name == "search_web":
                        if search_disabled or search_calls >= self.settings.max_search_calls:
                            result: dict[str, Any] = {
                                "query": str(fc_args.get("query", "")),
                                "results": [],
                                "search_blocked": True,
                                "note": (
                                    "Search limit reached or rephrased search returned 0 results. "
                                    "Call finish(research_notes) using the job page text already gathered."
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
                                            "broader terms, or call finish(research_notes) using the job page text."
                                        )
                                    else:
                                        search_disabled = True
                                        result["note"] = (
                                            "Rephrased search also returned 0 results. Do not search again; "
                                            "call finish(research_notes) with the job page text already gathered."
                                        )
                                else:
                                    empty_search_calls = 0
                                    gathered_context.append(
                                        f"Search ({fc_args.get('query', '')}): "
                                        + json.dumps(items)[:2500]
                                    )
                    else:
                        result = await asyncio.to_thread(
                            self._execute_tool,
                            fc_name,
                            fc_args,
                            run_output_dir=run_output_dir,
                        )
                        if fc_name == "read_page":
                            content_text = str(result.get("content", "")).strip()
                            if "error" in result or not content_text:
                                page_read_failed = True
                                if has_pasted_jd:
                                    session.emit(
                                        "plan",
                                        step=step,
                                        data={
                                            "fallback_used": "job_description",
                                            "message": (
                                                "Job URL fetch failed or was blocked; using pasted job description text."
                                            ),
                                        },
                                    )
                                    result["fallback_job_description"] = session.job_description
                                    result["note"] = (
                                        "Job URL could not be read; use the provided job description text "
                                        "and call finish(research_notes)."
                                    )
                                else:
                                    unavailable_noted = True
                                    session.emit(
                                        "plan",
                                        step=step,
                                        data={
                                            "job_details_unavailable": True,
                                            "message": (
                                                "Job details could not be read from the URL and no job description "
                                                "text was provided. Continuing without inventing company facts."
                                            ),
                                        },
                                    )
                                    result["note"] = (
                                        "Job details could not be read and no job description text was provided. "
                                        "Do not invent company facts; call finish(research_notes)."
                                    )
                            else:
                                page_read_ok = True
                                page_read_failed = False
                                gathered_context.append(
                                    f"Page {result.get('url', '')} ({result.get('title', '')}):\n"
                                    f"{content_text}"
                                )
                        elif fc_name == "save_output" and result.get("saved"):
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

            job_details_available = page_read_ok or has_pasted_jd or bool(gathered_context)
            if not page_read_failed and not gathered_context and research_notes:
                job_details_available = True
            if not job_details_available and not unavailable_noted:
                session.emit(
                    "plan",
                    step=len(session.events),
                    data={
                        "job_details_unavailable": True,
                        "message": (
                            "Job details could not be read from the URL and no job description "
                            "text was provided. Continuing without inventing company facts."
                        ),
                    },
                )

            draft_step = len(session.events)
            deliverables = await self._draft_deliverables(
                job_url=session.job_url,
                resume_text=session.resume_text,
                deadline_days=session.deadline_days,
                research_notes=research_notes,
                gathered_context=gathered_context,
                job_details_available=job_details_available,
                session=session,
                step=draft_step,
            )
            session.deliverables = deliverables
            session.emit(
                "draft_completed",
                step=draft_step,
                data={
                    "forced_at_max_steps": not bool(research_notes) and not time_budget_hit,
                    "time_budget_reached": time_budget_hit,
                    "deliverables": deliverables.model_dump(),
                },
            )

            if _budget_exceeded():
                session.emit(
                    "plan",
                    step=len(session.events),
                    data={
                        "time_budget_reached": True,
                        "message": (
                            f"Time budget ({int(self.settings.time_budget_seconds)}s) reached; "
                            "returning best draft without extra critic pass."
                        ),
                    },
                )
            else:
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
                    if _budget_exceeded():
                        session.emit(
                            "plan",
                            step=len(session.events),
                            data={
                                "time_budget_reached": True,
                                "message": (
                                    f"Time budget ({int(self.settings.time_budget_seconds)}s) reached "
                                    "after critic; returning best draft."
                                ),
                            },
                        )
                    else:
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
                        if _budget_exceeded():
                            session.emit(
                                "plan",
                                step=len(session.events),
                                data={
                                    "time_budget_reached": True,
                                    "message": (
                                        f"Time budget ({int(self.settings.time_budget_seconds)}s) reached "
                                        "after revision; returning revised draft."
                                    ),
                                },
                            )
                        else:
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
            session.close_stream()
