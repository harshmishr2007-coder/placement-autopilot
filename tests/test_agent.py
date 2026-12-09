"""Tests for app/agent.py: Gemini function-calling loop, critic/revision, max steps, and re-plan."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.agent import PlacementAgent, RunSession
from app.config import Settings, get_gemini_api_key


def _make_fc_response(
    *,
    name: str | None = None,
    args: dict[str, Any] | None = None,
    text: str = "",
) -> Any:
    """Create a minimal Gemini GenerateContentResponse-compatible stub."""
    parts: list[Any] = []
    if text:
        parts.append(SimpleNamespace(text=text))
    function_calls: list[Any] = []
    if name is not None:
        fc = SimpleNamespace(name=name, args=args or {})
        function_calls.append(fc)
        parts.append(SimpleNamespace(function_call=fc))
    content = SimpleNamespace(role="model", parts=parts)
    candidate = SimpleNamespace(content=content)
    return SimpleNamespace(
        candidates=[candidate],
        function_calls=function_calls,
        text=text,
    )


def _make_json_response(payload: dict[str, Any]) -> Any:
    raw = json.dumps(payload)
    return _make_fc_response(text=raw)


class FakeModels:
    """Scripted stub for client.models.generate_content."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        call_index = len(self.calls)
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._handler(call_index, model, contents, config)


class FakeGeminiClient:
    """Stub mimicking google.genai.Client."""

    def __init__(self, handler: Any) -> None:
        self.models = FakeModels(handler)


def test_agent_loop_runs_tools_critic_pass_and_records_events(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "app.agent.read_page",
        lambda url, **kw: {"url": url, "title": "Acme AI Role", "content": "Python FastAPI Gemini", "bytes_read": 250, "truncated": False},
    )
    monkeypatch.setattr(
        "app.agent.search_web",
        lambda query, **kw: {"query": query, "results": [{"title": "Acme News", "url": "https://acme.dev", "snippet": "AI startup"}]},
    )

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if idx == 0:
            return _make_fc_response(
                name="read_page",
                args={"url": "https://acme.dev/jobs/1"},
                text="Reading the job posting first.",
            )
        if idx == 1:
            return _make_fc_response(
                name="search_web",
                args={"query": "Acme AI tech stack"},
            )
        if idx == 2:
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Acme builds AI dev tools using Python and FastAPI.",
                    "tailored_resume_summary": "Backend engineer experienced in Python and FastAPI.",
                    "cover_email_draft": "Dear Acme team, excited to apply for the AI role.",
                    "prep_plan": "Day 1: Review Python/FastAPI.\nDay 2-5: Practice system design.",
                },
            )
        # Critic call
        return _make_json_response({"score": 8, "weaknesses": ["Could add more metrics."]})

    client = FakeGeminiClient(handler)
    settings = Settings(model_primary="gemini-3.6-flash", output_dir=tmp_path)
    agent = PlacementAgent(settings=settings, client=client)
    session = RunSession(
        run_id="run-pass",
        job_url="https://acme.dev/jobs/1",
        resume_text="Built FastAPI microservices in Python for 3 years.",
        deadline_days=5,
    )

    result = asyncio.run(agent.run(session))
    assert result.company_brief.startswith("Acme builds")
    assert session.status == "completed"
    assert session.revised is False
    assert session.critic is not None
    assert session.critic.score == 8

    event_types = [e.type for e in session.events]
    assert "run_started" in event_types
    assert "plan" in event_types
    assert event_types.count("tool_call") == 3
    assert event_types.count("tool_result") == 3
    assert "draft_completed" in event_types
    assert "critic_score" in event_types
    assert "revision" not in event_types
    assert event_types[-1] == "run_completed"
    assert (tmp_path / "run-pass" / "prep_plan.md").exists()


def test_agent_revises_once_when_critic_score_below_7(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "app.agent.read_page",
        lambda url, **kw: {"url": url, "title": "Role", "content": "FastAPI", "bytes_read": 50, "truncated": False},
    )

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if idx == 0:
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Short brief",
                    "tailored_resume_summary": "Short summary",
                    "cover_email_draft": "Short email",
                    "prep_plan": "Day 1-5 plan",
                },
            )
        if idx == 1:
            return _make_json_response({"score": 5, "weaknesses": ["Too generic", "Missing role specifics"]})
        if idx == 2:
            return _make_json_response(
                {
                    "company_brief": "Detailed brief tailored to Acme's FastAPI stack.",
                    "tailored_resume_summary": "Tailored summary highlighting FastAPI and distributed systems.",
                    "cover_email_draft": "Personalized email referencing Acme's recent launch.",
                    "prep_plan": "Day 1: APIs\nDay 2: Async\nDay 3: Testing\nDay 4: System Design\nDay 5: Mock",
                }
            )
        if idx == 3:
            return _make_json_response({"score": 9, "weaknesses": []})
        raise AssertionError("Should revise and re-score only once!")

    agent = PlacementAgent(settings=Settings(output_dir=tmp_path), client=FakeGeminiClient(handler))
    session = RunSession(
        run_id="run-revise",
        job_url="https://acme.dev/jobs/1",
        resume_text="Python developer with FastAPI experience.",
    )

    result = asyncio.run(agent.run(session))
    assert session.revised is True
    assert session.critic is not None and session.critic.score == 9
    assert "Detailed brief" in result.company_brief
    assert [e.type for e in session.events].count("revision") == 1
    critic_events = [e for e in session.events if e.type == "critic_score"]
    assert len(critic_events) == 2
    assert critic_events[0].data["score"] == 5
    assert critic_events[1].data["score"] == 9
    assert critic_events[1].data["after_revision"] is True
    assert critic_events[1].data["previous_score"] == 5


def test_agent_enforces_max_12_steps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "app.agent.search_web",
        lambda query, **kw: {"query": query, "results": []},
    )

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if idx < 12:
            return _make_fc_response(name="search_web", args={"query": f"query {idx}"})
        if idx == 12:
            return _make_json_response(
                {
                    "company_brief": "Synthesized brief at limit",
                    "tailored_resume_summary": "Synthesized summary",
                    "cover_email_draft": "Synthesized email",
                    "prep_plan": "Day 1-5 synthesized",
                }
            )
        return _make_json_response({"score": 8, "weaknesses": []})

    client = FakeGeminiClient(handler)
    agent = PlacementAgent(settings=Settings(max_steps=12, output_dir=tmp_path), client=client)
    session = RunSession(
        run_id="run-max",
        job_url="https://acme.dev/jobs/1",
        resume_text="Experienced software engineer in Python.",
    )

    result = asyncio.run(agent.run(session))
    assert result.company_brief == "Synthesized brief at limit"
    tool_calls = [e for e in session.events if e.type == "tool_call"]
    assert len(tool_calls) == 12
    draft_ev = next(e for e in session.events if e.type == "draft_completed")
    assert draft_ev.data["forced_at_max_steps"] is True


def test_agent_mid_run_deadline_update_triggers_replan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "app.agent.read_page",
        lambda url, **kw: {"url": url, "title": "Role", "content": "Job desc", "bytes_read": 40, "truncated": False},
    )

    session = RunSession(
        run_id="run-replan",
        job_url="https://acme.dev/jobs/1",
        resume_text="Experienced Python developer.",
        deadline_days=5,
    )
    agent: PlacementAgent

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if idx == 0:
            # Simulate POST /update arriving right as step 1 finishes
            session.deadline_days = 2
            session.request_deadline_update(2)
            return _make_fc_response(name="read_page", args={"url": "https://acme.dev/jobs/1"})
        if idx == 1:
            # Verify the deadline update prompt was injected into Gemini contents
            serialized = str(contents)
            assert "2 days" in serialized
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Acme brief",
                    "tailored_resume_summary": "Tailored summary",
                    "cover_email_draft": "Cover email",
                    "prep_plan": "Day 1: Core prep\nDay 2: Mock interview",
                },
            )
        return _make_json_response({"score": 9, "weaknesses": []})

    agent = PlacementAgent(settings=Settings(output_dir=tmp_path), client=FakeGeminiClient(handler))
    result = asyncio.run(agent.run(session))
    assert "Day 2:" in result.prep_plan
    replan_events = [e for e in session.events if e.type == "replan"]
    assert len(replan_events) == 1
    assert replan_events[0].data["new_deadline_days"] == 2


def test_gemini_api_key_read_only_from_env_and_never_logged(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        get_gemini_api_key()

    secret = "AIzaSy-FAKE-TEST-SECRET-99999"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    with caplog.at_level(logging.DEBUG):
        assert get_gemini_api_key() == secret
        settings = Settings.from_env()
        assert secret not in repr(settings)
    assert secret not in caplog.text


def _make_multi_fc_response(calls: list[tuple[str, dict[str, Any]]]) -> Any:
    """Create a model response with multiple function calls in a single turn."""
    parts: list[Any] = []
    function_calls: list[Any] = []
    for name, args in calls:
        fc = SimpleNamespace(name=name, args=args)
        function_calls.append(fc)
        parts.append(SimpleNamespace(function_call=fc))
    content = SimpleNamespace(role="model", parts=parts)
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content)],
        function_calls=function_calls,
        text="",
    )


def test_history_roles_are_only_user_and_model_and_batches_multi_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "app.agent.read_page",
        lambda url, **kw: {"url": url, "title": "Role", "content": "Details", "bytes_read": 42, "truncated": False},
    )
    monkeypatch.setattr(
        "app.agent.search_web",
        lambda query, **kw: {"query": query, "results": [{"title": "Acme", "url": "https://acme.dev", "snippet": "AI"}]},
    )

    observed_roles_per_call: list[list[str]] = []

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if isinstance(contents, list):
            roles = [getattr(item, "role", None) for item in contents]
            observed_roles_per_call.append(roles)
            assert all(role in {"user", "model"} for role in roles), f"Invalid role in {roles}"
            assert "tool" not in roles

        if idx == 0:
            return _make_multi_fc_response(
                [
                    ("read_page", {"url": "https://acme.dev/jobs/1"}),
                    ("search_web", {"query": "Acme engineering"}),
                ]
            )
        if idx == 1:
            # History should be: [user prompt, model multi-fc, user with 2 function responses]
            assert observed_roles_per_call[-1] == ["user", "model", "user"]
            tool_reply = contents[-1]
            assert len(tool_reply.parts) == 2
            assert tool_reply.parts[0].function_response.name == "read_page"
            assert tool_reply.parts[1].function_response.name == "search_web"
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Acme brief",
                    "tailored_resume_summary": "Summary",
                    "cover_email_draft": "Email",
                    "prep_plan": "Day 1-5 plan",
                },
            )
        return _make_json_response({"score": 8, "weaknesses": []})

    agent = PlacementAgent(settings=Settings(output_dir=tmp_path), client=FakeGeminiClient(handler))
    session = RunSession(
        run_id="run-roles",
        job_url="https://acme.dev/jobs/1",
        resume_text="Python FastAPI backend developer.",
    )
    result = asyncio.run(agent.run(session))
    assert result.company_brief == "Acme brief"
    assert session.status == "completed"


def test_failing_tool_returns_error_to_model_and_does_not_crash_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def failing_read_page(url: str, **kw: Any) -> dict[str, Any]:
        req = httpx.Request("GET", url)
        resp = httpx.Response(502, request=req)
        raise httpx.HTTPStatusError("Server error '502 Bad Gateway'", request=req, response=resp)

    monkeypatch.setattr("app.agent.read_page", failing_read_page)
    monkeypatch.setattr(
        "app.agent.search_web",
        lambda query, **kw: {"query": query, "results": [{"title": "Acme Careers", "url": "https://acme.dev", "snippet": "Backend role"}]},
    )

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if idx == 0:
            return _make_fc_response(name="read_page", args={"url": "https://acme.dev/jobs/502"})
        if idx == 1:
            assert contents[-1].role == "user"
            fn_resp = contents[-1].parts[0].function_response
            assert fn_resp.name == "read_page"
            assert "502 Bad Gateway" in fn_resp.response["result"]["error"]
            return _make_fc_response(name="search_web", args={"query": "Acme Backend role"})
        if idx == 2:
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Acme brief from search fallback",
                    "tailored_resume_summary": "Tailored summary",
                    "cover_email_draft": "Cover email",
                    "prep_plan": "Day 1-5 prep plan",
                },
            )
        return _make_json_response({"score": 8, "weaknesses": []})

    agent = PlacementAgent(settings=Settings(output_dir=tmp_path), client=FakeGeminiClient(handler))
    session = RunSession(
        run_id="run-502-recovery",
        job_url="https://acme.dev/jobs/502",
        resume_text="Python FastAPI backend engineer.",
    )
    result = asyncio.run(agent.run(session))
    assert session.status == "completed"
    assert result.company_brief == "Acme brief from search fallback"
    assert all(e.type != "error" for e in session.events)
    tool_results = [e for e in session.events if e.type == "tool_result"]
    assert "502 Bad Gateway" in tool_results[0].data["result"]["error"]


class _FakeStatusError(Exception):
    """Exception carrying an HTTP status code like google.genai.errors.APIError."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def test_retry_on_503_twice_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if idx < 2:
            raise _FakeStatusError(503, "503 UNAVAILABLE")
        if idx == 2:
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Brief after retry",
                    "tailored_resume_summary": "Summary",
                    "cover_email_draft": "Email",
                    "prep_plan": "Day 1-5 plan",
                },
            )
        return _make_json_response({"score": 8, "weaknesses": []})

    agent = PlacementAgent(
        settings=Settings(output_dir=tmp_path),
        client=FakeGeminiClient(handler),
        sleep_fn=fake_sleep,
        jitter_fn=lambda base: base,
    )
    session = RunSession(
        run_id="run-503-retry",
        job_url="https://acme.dev/jobs/1",
        resume_text="Python FastAPI backend developer.",
    )
    result = asyncio.run(agent.run(session))
    assert session.status == "completed"
    assert result.company_brief == "Brief after retry"
    assert sleep_calls == [1.0, 2.0]
    retry_events = [e for e in session.events if e.type == "retry"]
    assert len(retry_events) == 2
    assert "retrying in 1s" in retry_events[0].data["message"]
    assert "retrying in 2s" in retry_events[1].data["message"]


def test_primary_fails_then_fallback_succeeds(tmp_path: Path) -> None:
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    seen_models: list[str] = []

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        seen_models.append(model)
        if model == "gemini-3.6-flash":
            raise _FakeStatusError(503, "503 UNAVAILABLE")
        if idx == 4:
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Fallback brief",
                    "tailored_resume_summary": "Summary",
                    "cover_email_draft": "Email",
                    "prep_plan": "Day 1-5 plan",
                },
            )
        return _make_json_response({"score": 9, "weaknesses": []})

    agent = PlacementAgent(
        settings=Settings(
            model_primary="gemini-3.6-flash",
            model_fallback="gemini-3.5-flash-lite",
            output_dir=tmp_path,
        ),
        client=FakeGeminiClient(handler),
        sleep_fn=fake_sleep,
        jitter_fn=lambda base: base,
    )
    session = RunSession(
        run_id="run-fallback",
        job_url="https://acme.dev/jobs/1",
        resume_text="Python FastAPI backend developer.",
    )
    result = asyncio.run(agent.run(session))
    assert session.status == "completed"
    assert result.company_brief == "Fallback brief"
    # 4 attempts on primary (3 sleeps: 1s, 2s, 4s), then fallback model for finish & critic
    assert sleep_calls == [1.0, 2.0, 4.0]
    assert seen_models[:4] == ["gemini-3.6-flash"] * 4
    assert seen_models[4:] == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    fallback_events = [e for e in session.events if e.type == "fallback"]
    assert len(fallback_events) == 1
    assert fallback_events[0].data["to_model"] == "gemini-3.5-flash-lite"


def test_zero_search_results_rephrases_once_then_continues_and_caps_at_3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executed_queries: list[str] = []

    def empty_search(query: str, **kw: Any) -> dict[str, Any]:
        executed_queries.append(query)
        return {"query": query, "results": []}

    monkeypatch.setattr("app.agent.search_web", empty_search)
    monkeypatch.setattr(
        "app.agent.read_page",
        lambda url, **kw: {"url": url, "title": "Acme Role", "content": "Python FastAPI role", "bytes_read": 50, "truncated": False},
    )

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if idx == 0:
            return _make_fc_response(name="read_page", args={"url": "https://acme.dev/jobs/1"})
        if idx == 1:
            return _make_fc_response(name="search_web", args={"query": '"Acme" exact query'})
        if idx == 2:
            fn_resp = contents[-1].parts[0].function_response.response["result"]
            assert "Rephrase the query once" in fn_resp["note"]
            return _make_fc_response(name="search_web", args={"query": "Acme company"})
        if idx == 3:
            fn_resp = contents[-1].parts[0].function_response.response["result"]
            assert "Do not search again" in fn_resp["note"]
            # Even if the model tries a 3rd search, it is blocked without executing
            return _make_fc_response(name="search_web", args={"query": "Acme again"})
        if idx == 4:
            fn_resp = contents[-1].parts[0].function_response.response["result"]
            assert fn_resp.get("search_blocked") is True
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Brief from job page text",
                    "tailored_resume_summary": "Summary",
                    "cover_email_draft": "Email",
                    "prep_plan": "Day 1-5 plan",
                },
            )
        return _make_json_response({"score": 8, "weaknesses": []})

    agent = PlacementAgent(settings=Settings(output_dir=tmp_path), client=FakeGeminiClient(handler))
    session = RunSession(
        run_id="run-zero-search",
        job_url="https://acme.dev/jobs/1",
        resume_text="Python FastAPI backend engineer.",
    )
    result = asyncio.run(agent.run(session))
    assert session.status == "completed"
    assert result.company_brief == "Brief from job page text"
    assert executed_queries == ['"Acme" exact query', "Acme company"]


def test_all_attempts_fail_preserves_partial_results_and_400_does_not_retry(
    tmp_path: Path,
) -> None:
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    def handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        if idx == 0:
            return _make_fc_response(
                name="save_output",
                args={"name": "company_brief.md", "text": "Partial company brief saved early."},
            )
        if idx == 1:
            return _make_fc_response(
                name="finish",
                args={
                    "company_brief": "Full drafted brief",
                    "tailored_resume_summary": "Drafted summary",
                    "cover_email_draft": "Drafted email",
                    "prep_plan": "Drafted plan",
                },
            )
        # Critic fails with 503 on all 4 primary attempts + fallback
        raise _FakeStatusError(503, "503 UNAVAILABLE")

    agent = PlacementAgent(
        settings=Settings(output_dir=tmp_path),
        client=FakeGeminiClient(handler),
        sleep_fn=fake_sleep,
        jitter_fn=lambda base: base,
    )
    session = RunSession(
        run_id="run-partial-error",
        job_url="https://acme.dev/jobs/1",
        resume_text="Python FastAPI backend engineer.",
    )
    with pytest.raises(_FakeStatusError):
        asyncio.run(agent.run(session))

    assert session.status == "failed"
    assert sleep_calls == [1.0, 2.0, 4.0]
    err_event = session.events[-1]
    assert err_event.type == "error"
    assert err_event.data["partial_deliverables"]["company_brief"] == "Full drafted brief"

    # Also verify non-retryable 400 fails immediately without sleeping
    sleep_calls.clear()

    def bad_request_handler(idx: int, model: str, contents: Any, config: Any) -> Any:
        raise _FakeStatusError(400, "400 INVALID_ARGUMENT")

    agent_400 = PlacementAgent(
        settings=Settings(output_dir=tmp_path),
        client=FakeGeminiClient(bad_request_handler),
        sleep_fn=fake_sleep,
    )
    session_400 = RunSession(
        run_id="run-400",
        job_url="https://acme.dev/jobs/1",
        resume_text="Python FastAPI backend engineer.",
    )
    with pytest.raises(_FakeStatusError):
        asyncio.run(agent_400.run(session_400))
    assert sleep_calls == []
    assert all(e.type not in {"retry", "fallback"} for e in session_400.events)
