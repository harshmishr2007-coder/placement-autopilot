"""Integration tests for FastAPI endpoints: /health, /run (SSE), /update, /approve."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent import PlacementAgent
from app.config import Settings
from app.main import create_app


def _parse_sse_frames(body: str) -> list[dict[str, Any]]:
    """Parse raw SSE text into a list of {event, data} dicts."""
    frames: list[dict[str, Any]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if data_line:
            frames.append({"event": event_name, "data": json.loads(data_line)})
    return frames


def _build_fake_agent(tmp_path: Path) -> PlacementAgent:
    class FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            idx = self.calls
            self.calls += 1
            if idx == 0:
                fc = SimpleNamespace(
                    name="finish",
                    args={
                        "company_brief": "Acme brief",
                        "tailored_resume_summary": "Tailored Python summary",
                        "cover_email_draft": "Hello Acme team",
                        "prep_plan": "Day 1-5 plan",
                    },
                )
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(function_call=fc)]))],
                    function_calls=[fc],
                    text="",
                )
            if idx == 1:
                text = json.dumps({"score": 8, "weaknesses": []})
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(text=text)]))],
                    function_calls=[],
                    text=text,
                )
            # Re-plan response for POST /update
            text = json.dumps({"prep_plan": "Day 1: Focus\nDay 2: Practice\nDay 3: Final review"})
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(text=text)]))],
                function_calls=[],
                text=text,
            )

    fake_client = SimpleNamespace(models=FakeModels())
    return PlacementAgent(settings=Settings(output_dir=tmp_path), client=fake_client)


def test_frontend_static_files_served_at_root(tmp_path: Path) -> None:
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "text/html" in index_resp.headers["content-type"]
    html = index_resp.text
    assert 'lang="en"' in html
    assert 'role="log"' in html
    assert 'aria-live="polite"' in html
    assert 'role="tablist"' in html
    assert "Draft, not approved" in html
    assert "critic-score-badge" in html
    assert "Autonomous AI agent" in html

    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert "prefers-reduced-motion" in css_resp.text

    js_resp = client.get("/app.js")
    assert js_resp.status_code == 200
    assert "textContent" in js_resp.text
    assert "innerHTML" not in js_resp.text


def test_health_endpoint_does_not_leak_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret = "AIzaSy-DO-NOT-LEAK-12345"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model"] == "gemini-3.6-flash"
    assert secret not in resp.text


def test_run_rejects_non_http_url_and_oversized_inputs(tmp_path: Path) -> None:
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    resp = client.post(
        "/run",
        json={"job_url": "file:///etc/passwd", "resume_text": "Python FastAPI engineer with 4 years experience."},
    )
    assert resp.status_code == 422

    # Resume > 8000 chars rejected cleanly without echoing full resume text
    long_resume = "Python engineer. " * 600
    assert len(long_resume) > 8000
    resp_long_resume = client.post(
        "/run",
        json={"job_url": "https://acme.dev/jobs/1", "resume_text": long_resume},
    )
    assert resp_long_resume.status_code == 422
    assert long_resume[:100] not in resp_long_resume.text

    # Job URL > 2000 chars rejected cleanly
    long_url = "https://acme.dev/jobs/" + ("a" * 2000)
    resp_long_url = client.post(
        "/run",
        json={"job_url": long_url, "resume_text": "Python FastAPI engineer with 4 years experience."},
    )
    assert resp_long_url.status_code == 422


def test_security_headers_cors_and_rate_limit(tmp_path: Path) -> None:
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    # Security headers and CORS check
    health_resp = client.get("/health", headers={"Origin": "https://evil.example"})
    assert health_resp.status_code == 200
    assert health_resp.headers["x-content-type-options"] == "nosniff"
    assert health_resp.headers["x-frame-options"] == "DENY"
    assert health_resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "access-control-allow-origin" not in health_resp.headers

    allowed_resp = client.get("/health", headers={"Origin": "http://127.0.0.1:8000"})
    assert allowed_resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

    # Rate limit: 5 runs per minute per IP allowed, 6th returns 429
    payload = {
        "job_url": "https://acme.dev/jobs/1",
        "resume_text": "Python FastAPI engineer with 4 years experience.",
    }
    for _ in range(5):
        r = client.post("/run", json=payload, headers={"X-Forwarded-For": "203.0.113.42"})
        assert r.status_code == 200

    blocked = client.post("/run", json=payload, headers={"X-Forwarded-For": "203.0.113.42"})
    assert blocked.status_code == 429
    assert "Rate limit exceeded" in blocked.json()["detail"]
    assert int(blocked.headers["retry-after"]) >= 1


def test_run_sse_update_and_approve_flow(tmp_path: Path) -> None:
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    with client.stream(
        "POST",
        "/run",
        json={
            "job_url": "https://acme.dev/jobs/ai",
            "resume_text": "Python FastAPI engineer with 4 years experience.",
            "deadline_days": 5,
        },
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        run_id = resp.headers["x-run-id"]
        raw_sse = resp.read().decode("utf-8")

    frames = _parse_sse_frames(raw_sse)
    event_names = [f["event"] for f in frames]
    assert event_names[0] == "run_started"
    assert "draft_completed" in event_names
    assert "critic_score" in event_names
    assert event_names[-1] == "run_completed"

    # Trigger deadline update to 3 days
    upd = client.post("/update", json={"run_id": run_id, "deadline_days": 3})
    assert upd.status_code == 200
    assert upd.json()["deadline_days"] == 3
    assert "Day 3:" in upd.json()["prep_plan"]

    # Approve the deliverables
    appr = client.post(
        "/approve",
        json={"run_id": run_id, "approved": True, "feedback": "Looks great!"},
    )
    assert appr.status_code == 200
    assert appr.json()["status"] == "approved"
    assert appr.json()["approved"] is True
    assert "Day 3:" in appr.json()["deliverables"]["prep_plan"]


def test_approve_and_update_return_404_for_unknown_run(tmp_path: Path) -> None:
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    assert client.post("/approve", json={"run_id": "missing", "approved": True}).status_code == 404
    assert client.post("/update", json={"run_id": "missing", "deadline_days": 3}).status_code == 404


def test_mid_run_update_and_approval_gate_over_sse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import threading

    search_started = threading.Event()
    allow_search_finish = threading.Event()

    def slow_search(query: str, **kw: Any) -> dict[str, Any]:
        search_started.set()
        allow_search_finish.wait(timeout=5.0)
        return {"query": query, "results": []}

    monkeypatch.setattr("app.agent.search_web", slow_search)

    class SlowModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            idx = self.calls
            self.calls += 1
            if idx == 0:
                fc = SimpleNamespace(name="search_web", args={"query": "Acme"})
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(function_call=fc)]))],
                    function_calls=[fc],
                    text="",
                )
            if idx == 1:
                assert "4 days" in str(contents)
                fc = SimpleNamespace(
                    name="finish",
                    args={
                        "company_brief": "Acme brief",
                        "tailored_resume_summary": "Summary",
                        "cover_email_draft": "Email",
                        "prep_plan": "Day 1-4 plan",
                    },
                )
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(function_call=fc)]))],
                    function_calls=[fc],
                    text="",
                )
            text = json.dumps({"score": 9, "weaknesses": []})
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(text=text)]))],
                function_calls=[],
                text=text,
            )

    agent = PlacementAgent(settings=Settings(output_dir=tmp_path), client=SimpleNamespace(models=SlowModels()))
    app = create_app(agent=agent)
    manager = app.state.run_manager

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async def drive_mid_run_actions() -> None:
                while not search_started.is_set():
                    await asyncio.sleep(0.01)
                run_id = next(iter(manager.runs))
                upd = await client.post("/update", json={"run_id": run_id, "deadline_days": 4})
                assert upd.status_code == 200
                assert upd.json()["replan_mode"] == "mid_run"
                allow_search_finish.set()

                session = manager.runs[run_id]
                while session.status != "awaiting_approval":
                    await asyncio.sleep(0.01)
                appr = await client.post(
                    "/approve",
                    json={"run_id": run_id, "approved": True, "feedback": "Ship it"},
                )
                assert appr.status_code == 200
                assert appr.json()["status"] == "approved"

            driver = asyncio.create_task(drive_mid_run_actions())
            resp = await client.post(
                "/run",
                json={
                    "job_url": "https://acme.dev/jobs/1",
                    "resume_text": "Python backend engineer with FastAPI.",
                    "deadline_days": 5,
                    "require_approval": True,
                },
            )
            await driver

            assert resp.status_code == 200
            frames = _parse_sse_frames(resp.text)
            seen_events = [f["event"] for f in frames]
            assert "replan" in seen_events
            assert "awaiting_approval" in seen_events
            assert "approved" in seen_events
            assert seen_events[-1] == "run_completed"

    asyncio.run(scenario())
