"""Sandboxed tools for Placement Autopilot: web search, page reading, and output saving."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

from app.config import (
    HTTP_TIMEOUT_SECONDS,
    MAX_JOB_URL_CHARS,
    MAX_OUTPUT_TEXT_CHARS,
    MAX_PAGE_BYTES,
    MAX_PAGE_TEXT_CHARS,
    MAX_REDIRECTS,
    MAX_SEARCH_RESULTS,
    MODEL_PRIMARY,
    Settings,
)

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_ALLOWED_EXTENSIONS = {".md", ".txt", ".json"}
_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
}
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_USER_AGENT = _BROWSER_USER_AGENT


class ToolValidationError(ValueError):
    """Raised when a tool argument fails safety or format validation."""


def _is_public_ip(raw_ip: str) -> bool:
    """Return True only if ``raw_ip`` is a globally routable public IP address."""
    ip = ipaddress.ip_address(raw_ip)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def validate_url(url: str) -> str:
    """Validate that ``url`` is an http(s) URL pointing to a public host.

    Blocks non-http(s) schemes, embedded credentials, localhost aliases,
    private/loopback/link-local/reserved IP literals, and DNS targets that
    resolve to non-public IP addresses.
    """
    if not isinstance(url, str):
        raise ToolValidationError("URL must be a string.")
    cleaned = url.strip()
    if not cleaned or len(cleaned) > MAX_JOB_URL_CHARS:
        raise ToolValidationError(
            f"URL must be a non-empty string under {MAX_JOB_URL_CHARS} characters."
        )

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ToolValidationError(f"Unsupported URL scheme '{parsed.scheme}'; only http/https allowed.")
    if parsed.username or parsed.password:
        raise ToolValidationError("URLs with embedded credentials are not allowed.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ToolValidationError("URL must include a valid hostname.")
    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(_BLOCKED_HOST_SUFFIXES):
        raise ToolValidationError(f"Blocked local/internal hostname: '{hostname}'.")

    # Reject IP literals directly before attempting DNS resolution.
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if not _is_public_ip(str(ip_literal)):
            raise ToolValidationError(f"Blocked non-public IP address: '{hostname}'.")
        return cleaned

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ToolValidationError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not addr_info:
        raise ToolValidationError(f"Hostname '{hostname}' resolved to no addresses.")

    for entry in addr_info:
        resolved_ip = entry[4][0]
        # Strip IPv6 zone index if present (e.g., fe80::1%eth0).
        resolved_ip = resolved_ip.split("%", 1)[0]
        if not _is_public_ip(resolved_ip):
            raise ToolValidationError(
                f"Hostname '{hostname}' resolves to non-public IP '{resolved_ip}'."
            )

    return cleaned


def _read_bounded_body(response: httpx.Response, max_bytes: int) -> tuple[bytes, bool]:
    """Read at most ``max_bytes`` from a streaming httpx response."""
    chunks: list[bytes] = []
    total = 0
    truncated = False

    for chunk in response.iter_bytes():
        if not chunk:
            continue
        remaining = max_bytes - total
        if len(chunk) > remaining:
            if remaining > 0:
                chunks.append(chunk[:remaining])
                total += remaining
            truncated = True
            break
        chunks.append(chunk)
        total += len(chunk)

    return b"".join(chunks), truncated


def _fetch_url_safely(
    url: str,
    *,
    timeout: float,
    max_bytes: int,
    max_redirects: int = MAX_REDIRECTS,
) -> tuple[bytes, str, str, bool]:
    """Fetch ``url`` with manual redirect validation, timeout, and byte limit."""
    current_url = validate_url(url)
    headers = {
        "User-Agent": _BROWSER_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
        for _ in range(max_redirects + 1):
            with client.stream("GET", current_url, headers=headers) as response:
                if response.status_code in _REDIRECT_STATUSES:
                    location = response.headers.get("location")
                    if not location:
                        raise ToolValidationError("Redirect response missing Location header.")
                    next_url = urljoin(current_url, location)
                    current_url = validate_url(next_url)
                    continue

                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                raw_bytes, truncated = _read_bounded_body(response, max_bytes)
                return raw_bytes, content_type, current_url, truncated

    raise ToolValidationError(f"Exceeded maximum redirects ({max_redirects}).")


def _is_transient_fetch_error(exc: httpx.HTTPError) -> bool:
    """Return True if an HTTP fetch error is transient and worth one retry."""
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    return False


def _extract_readable_text(raw_bytes: bytes, content_type: str) -> tuple[str, str]:
    """Convert HTML or plain-text bytes into (title, clean_text)."""
    decoded = raw_bytes.decode("utf-8", errors="replace")
    lower_ct = content_type.lower()
    looks_like_html = "html" in lower_ct or "<html" in decoded[:1000].lower() or "<body" in decoded[:2000].lower()

    if not looks_like_html:
        lines = [line.strip() for line in decoded.splitlines() if line.strip()]
        return "", "\n".join(lines)

    soup = BeautifulSoup(decoded, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()

    text = soup.get_text("\n", strip=True)
    normalized_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    clean_text = "\n".join(line for line in normalized_lines if line)
    return title, clean_text


def read_page(
    url: str,
    *,
    timeout: float = HTTP_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAGE_BYTES,
    max_chars: int = MAX_PAGE_TEXT_CHARS,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Fetch a public HTTP(S) web page (with one transient retry) and extract readable text.

    Args:
        url: Target http(s) URL to read.
        timeout: Request timeout in seconds (defaults to 10s).
        max_bytes: Maximum raw response bytes to download.
        max_chars: Maximum extracted text characters to return.
        sleep_fn: Optional sleep function used before the single retry.

    Returns:
        Dictionary containing final ``url``, ``title``, ``content``,
        ``bytes_read``, and ``truncated`` flag.
    """
    sleeper = sleep_fn or time.sleep
    last_exc: httpx.HTTPError | None = None
    for attempt in range(2):
        try:
            raw_bytes, content_type, final_url, byte_truncated = _fetch_url_safely(
                url,
                timeout=timeout,
                max_bytes=max_bytes,
            )
            break
        except ToolValidationError:
            raise
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt == 0 and _is_transient_fetch_error(exc):
                sleeper(0.5)
                continue
            raise
    else:
        assert last_exc is not None
        raise last_exc

    title, text = _extract_readable_text(raw_bytes, content_type)
    char_truncated = len(text) > max_chars
    if char_truncated:
        text = text[:max_chars]

    return {
        "url": final_url,
        "title": title,
        "content": text,
        "bytes_read": len(raw_bytes),
        "truncated": byte_truncated or char_truncated,
    }


def _search_with_gemini_grounding(
    query: str,
    *,
    client: Any,
    model: str,
    max_results: int,
) -> dict[str, Any]:
    """Use Gemini's built-in Google Search grounding tool to answer and cite web sources."""
    response = client.models.generate_content(
        model=model,
        contents=f"Search the web and summarize factual findings for: {query}",
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.1,
        ),
    )
    candidates = getattr(response, "candidates", None) or []
    summary = (getattr(response, "text", None) or "").strip()
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    if candidates:
        gm = getattr(candidates[0], "grounding_metadata", None)
        chunks = getattr(gm, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            if web is None:
                continue
            title = str(getattr(web, "title", "") or "").strip()
            uri = str(getattr(web, "uri", "") or "").strip()
            if not uri or uri in seen_urls:
                continue
            seen_urls.add(uri)
            results.append(
                {
                    "title": title or uri,
                    "url": uri,
                    "snippet": summary[:300] if summary else "",
                }
            )
            if len(results) >= max_results:
                break

    if not results and summary:
        # Grounding returned a factual answer without web chunks; treat empty chunks cleanly.
        return {"query": query, "summary": summary, "results": [], "source": "google_search"}

    return {"query": query, "summary": summary, "results": results, "source": "google_search"}


def _search_with_json_apis(
    query: str,
    *,
    max_results: int,
    timeout: float,
    max_bytes: int,
) -> dict[str, Any]:
    """Fallback to bot-friendly JSON APIs (DuckDuckGo Instant Answer + Wikipedia API)."""
    results: list[dict[str, str]] = []
    headers = {"User-Agent": _USER_AGENT, "Accept": "application/json"}

    with httpx.Client(timeout=timeout, follow_redirects=False) as http_client:
        ddg_resp = http_client.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
            headers=headers,
        )
        ddg_resp.raise_for_status()
        if len(ddg_resp.content) <= max_bytes:
            ddg_data = ddg_resp.json()
            abstract_url = str(ddg_data.get("AbstractURL", "")).strip()
            abstract_text = str(ddg_data.get("AbstractText", "")).strip()
            heading = str(ddg_data.get("Heading", "")).strip()
            if abstract_url and abstract_text:
                results.append(
                    {
                        "title": heading or query,
                        "url": abstract_url,
                        "snippet": abstract_text[:400],
                    }
                )
            for topic in ddg_data.get("RelatedTopics", []):
                if len(results) >= max_results:
                    break
                if isinstance(topic, dict) and topic.get("FirstURL") and topic.get("Text"):
                    results.append(
                        {
                            "title": str(topic.get("Text", ""))[:80],
                            "url": str(topic["FirstURL"]),
                            "snippet": str(topic.get("Text", ""))[:300],
                        }
                    )

        if len(results) < max_results:
            wiki_resp = http_client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "format": "json",
                    "srlimit": str(max_results - len(results)),
                },
                headers=headers,
            )
            wiki_resp.raise_for_status()
            if len(wiki_resp.content) <= max_bytes:
                wiki_items = wiki_resp.json().get("query", {}).get("search", [])
                for item in wiki_items:
                    title = str(item.get("title", "")).strip()
                    if not title:
                        continue
                    snippet = BeautifulSoup(str(item.get("snippet", "")), "html.parser").get_text(" ", strip=True)
                    wiki_url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
                    results.append({"title": title, "url": wiki_url, "snippet": snippet})
                    if len(results) >= max_results:
                        break

    return {"query": query, "results": results[:max_results], "source": "json_api"}


def search_web(
    query: str,
    *,
    max_results: int = MAX_SEARCH_RESULTS,
    timeout: float = HTTP_TIMEOUT_SECONDS,
    max_bytes: int = MAX_PAGE_BYTES,
    client: Any | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Search the public web using Gemini Google Search grounding, with JSON API fallback.

    Args:
        query: Non-empty search query string.
        max_results: Maximum number of results to return.
        timeout: HTTP timeout in seconds (defaults to 10s).
        max_bytes: Maximum response bytes to read from fallback search APIs.
        client: Optional pre-configured Gemini client.
        model: Optional Gemini model override for grounding search.

    Returns:
        Dictionary with ``query`` and ``results`` list of ``{title, url, snippet}``.
    """
    if not isinstance(query, str):
        raise ToolValidationError("Search query must be a string.")
    clean_query = query.strip()
    if not clean_query or len(clean_query) > 500:
        raise ToolValidationError("Search query must be 1 to 500 characters.")

    search_client = client
    if search_client is None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            search_client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=int(timeout * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )

    if search_client is not None:
        target_model = model or Settings.from_env().model_primary or MODEL_PRIMARY
        try:
            grounded = _search_with_gemini_grounding(
                clean_query,
                client=search_client,
                model=target_model,
                max_results=max_results,
            )
            if grounded["results"] or client is not None:
                return grounded
        except Exception:  # noqa: BLE001 - fall back to bot-friendly JSON APIs if grounding fails/429s
            if client is not None and not os.environ.get("ALLOW_JSON_SEARCH_FALLBACK", "1"):
                raise

    return _search_with_json_apis(
        clean_query,
        max_results=max_results,
        timeout=timeout,
        max_bytes=max_bytes,
    )


def save_output(
    name: str,
    text: str,
    *,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Safely persist a generated deliverable text to the configured output directory.

    Args:
        name: Safe filename (e.g., ``company_brief.md``). Path traversal is blocked.
        text: Non-empty text content to write.
        output_dir: Optional directory override (defaults to ``Settings.output_dir``).

    Returns:
        Dictionary confirming ``saved``, ``name``, ``path``, and ``bytes``.
    """
    if not isinstance(name, str):
        raise ToolValidationError("Output name must be a string.")
    clean_name = name.strip()
    if not clean_name or ".." in clean_name or not _SAFE_FILENAME_RE.match(clean_name):
        raise ToolValidationError(
            "Output name must be 1-100 safe filename characters [A-Za-z0-9._-] without '..'."
        )

    suffix = Path(clean_name).suffix.lower()
    if not suffix:
        clean_name = f"{clean_name}.md"
    elif suffix not in _ALLOWED_EXTENSIONS:
        raise ToolValidationError(
            f"Unsupported extension '{suffix}'; allowed: {sorted(_ALLOWED_EXTENSIONS)}."
        )

    if not isinstance(text, str) or not text.strip():
        raise ToolValidationError("Output text must be a non-empty string.")
    if len(text) > MAX_OUTPUT_TEXT_CHARS:
        raise ToolValidationError(
            f"Output text exceeds maximum allowed length ({MAX_OUTPUT_TEXT_CHARS} chars)."
        )

    base_dir = (output_dir or Settings.from_env().output_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    target = (base_dir / clean_name).resolve()
    if not target.is_relative_to(base_dir):
        raise ToolValidationError("Output path escapes configured output directory.")

    encoded = text.encode("utf-8")
    target.write_bytes(encoded)
    return {
        "saved": True,
        "name": clean_name,
        "path": str(target),
        "bytes": len(encoded),
    }
