"""Integration tests for stateless FastAPI endpoints and Vercel entrypoint."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from api.index import app as vercel_app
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
                fc = SimpleNamespace(name="finish", args={"research_notes": "Acme Python role."})
                return SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                role="model",
                                parts=[SimpleNamespace(function_call=fc)],
                            )
                        )
                    ],
                    function_calls=[fc],
                    text="",
                )
            if idx == 1:
                text = json.dumps(
                    {
                        "company_brief": "Acme brief",
                        "tailored_resume_summary": "Tailored Python summary",
                        "cover_email_draft": "Hello Acme team",
                        "prep_plan": "Day 1-5 plan",
                    }
                )
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(text=text)]))],
                    function_calls=[],
                    text=text,
                )
            if idx == 2:
                text = json.dumps({"score": 8, "weaknesses": []})
                return SimpleNamespace(
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(text=text)]))],
                    function_calls=[],
                    text=text,
                )
            text = json.dumps({"prep_plan": "Day 1: Focus\nDay 2: Practice\nDay 3: Final review"})
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[SimpleNamespace(text=text)]))],
                function_calls=[],
                text=text,
            )

    fake_client = SimpleNamespace(models=FakeModels())
    return PlacementAgent(settings=Settings(output_dir=tmp_path), client=fake_client)


def test_vercel_entrypoint_exposes_fastapi_app() -> None:
    assert vercel_app is not None
    client = TestClient(vercel_app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["stateless"] is True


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
    assert '<label for="job-description">Job description text (optional)</label>' in html
    assert 'id="job-description"' in html
    assert 'maxlength="6000"' in html

    css_resp = client.get("/styles.css")
    assert css_resp.status_code == 200
    assert "prefers-reduced-motion" in css_resp.text

    js_resp = client.get("/app.js")
    assert js_resp.status_code == 200
    assert "textContent" in js_resp.text
    assert "innerHTML" not in js_resp.text


def test_health_endpoint_and_api_alias_do_not_leak_api_key(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    secret = "AIzaSy-DO-NOT-LEAK-12345"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    for path in ("/health", "/api/health"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model"] == "gemini-3.5-flash-lite"
        assert body["stateless"] is True
        assert secret not in resp.text


def test_run_rejects_non_http_url_and_oversized_inputs(tmp_path: Path) -> None:
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    resp = client.post(
        "/run",
        json={"job_url": "file:///etc/passwd", "resume_text": "Python FastAPI engineer with 4 years experience."},
    )
    assert resp.status_code == 422

    long_resume = "Python engineer. " * 600
    assert len(long_resume) > 8000
    resp_long_resume = client.post(
        "/run",
        json={"job_url": "https://acme.dev/jobs/1", "resume_text": long_resume},
    )
    assert resp_long_resume.status_code == 422
    assert long_resume[:100] not in resp_long_resume.text

    long_url = "https://acme.dev/jobs/" + ("a" * 2000)
    resp_long_url = client.post(
        "/run",
        json={"job_url": long_url, "resume_text": "Python FastAPI engineer with 4 years experience."},
    )
    assert resp_long_url.status_code == 422

    long_jd = "Job duties. " * 600
    assert len(long_jd) > 6000
    resp_long_jd = client.post(
        "/run",
        json={
            "job_url": "https://acme.dev/jobs/1",
            "job_description": long_jd,
            "resume_text": "Python FastAPI engineer with 4 years experience.",
        },
    )
    assert resp_long_jd.status_code == 422
    assert long_jd[:100] not in resp_long_jd.text


def test_security_headers_cors_and_rate_limit(tmp_path: Path) -> None:
    app = create_app(agent=_build_fake_agent(tmp_path))
    client = TestClient(app)

    health_resp = client.get("/health", headers={"Origin": "https://evil.example"})
    assert health_resp.status_code == 200
    assert health_resp.headers["x-content-type-options"] == "nosniff"
    assert health_resp.headers["x-frame-options"] == "DENY"
    assert health_resp.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "access-control-allow-origin" not in health_resp.headers

    allowed_resp = client.get("/health", headers={"Origin": "http://127.0.0.1:8000"})
    assert allowed_resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"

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


def test_stateless_run_sse_update_sse_and_approve(tmp_path: Path) -> None:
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
        assert resp.headers["x-accel-buffering"] == "no"
        assert "no-transform" in resp.headers["cache-control"]
        run_id = resp.headers["x-run-id"]
        raw_sse = resp.read().decode("utf-8")

    frames = _parse_sse_frames(raw_sse)
    event_names = [f["event"] for f in frames]
    assert event_names[0] == "run_started"
    assert "draft_completed" in event_names
    assert "critic_score" in event_names
    assert event_names[-1] == "run_completed"
    deliverables = frames[-1]["data"]["data"]["deliverables"]

    # Stateless /update sends current deliverables and streams re-plan events via SSE
    with client.stream(
        "POST",
        "/update",
        json={
            "run_id": run_id,
            "job_url": "https://acme.dev/jobs/ai",
            "deadline_days": 3,
            "deliverables": deliverables,
        },
    ) as upd_resp:
        assert upd_resp.status_code == 200
        assert upd_resp.headers["content-type"].startswith("text/event-stream")
        upd_sse = upd_resp.read().decode("utf-8")

    upd_frames = _parse_sse_frames(upd_sse)
    upd_events = [f["event"] for f in upd_frames]
    assert "replan" in upd_events
    assert upd_events[-1] == "run_completed"
    assert "Day 3:" in upd_frames[-1]["data"]["data"]["deliverables"]["prep_plan"]

    # Stateless /approve
    appr = client.post(
        "/approve",
        json={"run_id": run_id, "approved": True, "feedback": "Looks great!"},
    )
    assert appr.status_code == 200
    assert appr.json()["status"] == "approved"
    assert appr.json()["approved"] is True
