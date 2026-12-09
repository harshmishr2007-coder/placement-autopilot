"""Tests for app/tools.py: SSRF protection, timeouts, byte caps, and safe output saving."""

from __future__ import annotations

import socket
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.tools import ToolValidationError, read_page, save_output, search_web, validate_url


def _mock_public_dns(monkeypatch: pytest.MonkeyPatch, ip: str = "93.184.216.34") -> None:
    """Stub socket.getaddrinfo to resolve any hostname to a public IP."""

    def fake_getaddrinfo(
        host: str,
        port: Any,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple[Any, ...]]:
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port or 80)))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)


class _FakeStreamResponse:
    """Minimal context-managed response stub for httpx.Client.stream."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        chunks: list[bytes] | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = httpx.Headers(headers or {"content-type": "text/html; charset=utf-8"})
        self._chunks = chunks or [b""]

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("GET", "https://example.com")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("HTTP error", request=req, response=resp)

    def iter_bytes(self):
        yield from self._chunks


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "javascript:alert(1)",
        "http://localhost/admin",
        "http://localhost.localdomain:8080",
        "http://127.0.0.1:8000",
        "http://10.0.0.5/internal",
        "http://172.16.10.1/metrics",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:8000/",
        "http://0.0.0.0/",
        "https://user:secret@example.com/jobs",
    ],
)
def test_validate_url_blocks_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(ToolValidationError):
        validate_url(bad_url)


def test_validate_url_blocks_dns_rebinding_to_private_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_public_dns(monkeypatch, ip="10.20.30.40")
    with pytest.raises(ToolValidationError, match="non-public IP"):
        validate_url("https://internal.example.com/secret")


def test_validate_url_allows_public_url(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_public_dns(monkeypatch, ip="93.184.216.34")
    assert validate_url("  https://example.com/careers/ai-engineer  ") == "https://example.com/careers/ai-engineer"


def test_read_page_extracts_text_and_enforces_byte_cap_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_public_dns(monkeypatch)
    recorded_timeouts: list[Any] = []

    class FakeClient:
        def __init__(self, *, timeout: float, follow_redirects: bool) -> None:
            assert follow_redirects is False
            recorded_timeouts.append(timeout)

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def stream(self, method: str, url: str, headers: dict[str, str] | None = None) -> _FakeStreamResponse:
            html = (
                b"<html><head><title>Acme Job</title><script>bad()</script></head>"
                b"<body><h1>Backend Engineer</h1><p>" + (b"A" * 200) + b"</p></body></html>"
            )
            return _FakeStreamResponse(chunks=[html[:80], html[80:]])

    monkeypatch.setattr(httpx, "Client", FakeClient)

    result = read_page("https://example.com/jobs/1", max_bytes=120, max_chars=500)
    assert recorded_timeouts == [10.0]
    assert result["bytes_read"] == 120
    assert result["truncated"] is True
    assert "bad()" not in result["content"]
    assert "Backend Engineer" in result["content"]


def test_read_page_blocks_redirect_to_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_public_dns(monkeypatch)

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def stream(self, method: str, url: str, headers: dict[str, str] | None = None) -> _FakeStreamResponse:
            return _FakeStreamResponse(
                status_code=302,
                headers={"location": "http://127.0.0.1:8080/internal"},
            )

    monkeypatch.setattr(httpx, "Client", FakeClient)

    with pytest.raises(ToolValidationError, match="non-public IP"):
        read_page("https://example.com/redirect")


def test_read_page_uses_browser_user_agent_and_retries_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_public_dns(monkeypatch)
    seen_headers: list[dict[str, str]] = []
    attempts = 0
    sleep_calls: list[float] = []

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def stream(self, method: str, url: str, headers: dict[str, str] | None = None) -> _FakeStreamResponse:
            nonlocal attempts
            attempts += 1
            seen_headers.append(headers or {})
            if attempts == 1:
                return _FakeStreamResponse(status_code=503)
            return _FakeStreamResponse(chunks=[b"<html><body><p>Recovered job posting content.</p></body></html>"])

    monkeypatch.setattr(httpx, "Client", FakeClient)

    result = read_page(
        "https://example.com/jobs/retry",
        sleep_fn=lambda d: sleep_calls.append(d),
    )
    assert attempts == 2
    assert sleep_calls == [0.5]
    assert seen_headers[0]["User-Agent"].startswith("Mozilla/5.0")
    assert "Recovered job posting content." in result["content"]


def test_search_web_uses_gemini_grounding_and_json_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    with pytest.raises(ToolValidationError):
        search_web("   ")

    # 1. Gemini Google Search grounding path
    fake_gemini = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kw: SimpleNamespace(
                text="Acme builds autonomous developer tools.",
                candidates=[
                    SimpleNamespace(
                        grounding_metadata=SimpleNamespace(
                            grounding_chunks=[
                                SimpleNamespace(
                                    web=SimpleNamespace(
                                        title="Acme Engineering",
                                        uri="https://acme.dev/about",
                                    )
                                )
                            ]
                        )
                    )
                ],
            )
        )
    )
    grounded = search_web("Acme engineering", client=fake_gemini, max_results=3)
    assert grounded["source"] == "google_search"
    assert grounded["results"] == [
        {
            "title": "Acme Engineering",
            "url": "https://acme.dev/about",
            "snippet": "Acme builds autonomous developer tools.",
        }
    ]

    # 2. Bot-friendly JSON API fallback when no Gemini key is set
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    class FakeHttpClient:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["timeout"] == 10.0

        def __enter__(self) -> FakeHttpClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get(self, url: str, **kwargs: Any) -> httpx.Response:
            req = httpx.Request("GET", url)
            if "api.duckduckgo.com" in url:
                return httpx.Response(
                    200,
                    json={
                        "Heading": "Acme",
                        "AbstractURL": "https://acme.dev",
                        "AbstractText": "Acme builds dev tools.",
                        "RelatedTopics": [],
                    },
                    request=req,
                )
            return httpx.Response(200, json={"query": {"search": []}}, request=req)

    monkeypatch.setattr(httpx, "Client", FakeHttpClient)
    fallback_res = search_web("Acme engineering", max_results=3)
    assert fallback_res["source"] == "json_api"
    assert fallback_res["results"][0]["url"] == "https://acme.dev"


def test_save_output_blocks_traversal_and_writes_safely(tmp_path: Path) -> None:
    with pytest.raises(ToolValidationError):
        save_output("../escape.md", "hello", output_dir=tmp_path)
    with pytest.raises(ToolValidationError):
        save_output("sub/file.md", "hello", output_dir=tmp_path)
    with pytest.raises(ToolValidationError):
        save_output("script.exe", "hello", output_dir=tmp_path)
    with pytest.raises(ToolValidationError):
        save_output("valid.md", "   ", output_dir=tmp_path)

    res = save_output("company_brief", "# Acme Brief\nGreat company.", output_dir=tmp_path)
    assert res["saved"] is True
    assert res["name"] == "company_brief.md"
    saved_file = tmp_path / "company_brief.md"
    assert saved_file.exists()
    assert "Great company." in saved_file.read_text(encoding="utf-8")
