"""Application configuration for Placement Autopilot.

All secrets (such as GEMINI_API_KEY) are read exclusively from environment
variables and are never logged or exposed in string representations.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

MODEL_PRIMARY = "gemini-3.5-flash-lite"
MODEL_FALLBACK = "gemini-3.6-flash"

# Backwards-compatible aliases
DEFAULT_GEMINI_MODEL = MODEL_PRIMARY
FALLBACK_GEMINI_MODEL = MODEL_FALLBACK

MAX_AGENT_STEPS = 8
MAX_SEARCH_CALLS = 2
TIME_BUDGET_SECONDS = 35.0
CRITIC_PASS_THRESHOLD = 7
DEFAULT_DEADLINE_DAYS = 5
MIN_DEADLINE_DAYS = 1
MAX_DEADLINE_DAYS = 90

RETRY_MAX_ATTEMPTS = 4
RETRY_BASE_DELAYS = (1.0, 2.0, 4.0)
RETRYABLE_STATUS_CODES = frozenset({429, 500, 503})

HTTP_TIMEOUT_SECONDS = 10.0
MAX_JOB_URL_CHARS = 2000
MAX_JOB_DESCRIPTION_CHARS = 6000
MAX_RESUME_CHARS = 8000
RATE_LIMIT_RUNS_PER_MINUTE = 5
DEFAULT_ALLOWED_ORIGINS = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:8080",
    "http://localhost:8080",
)
MAX_PAGE_BYTES = 512 * 1024  # 512 KB cap per downloaded page
MAX_PAGE_TEXT_CHARS = 6000
MAX_SEARCH_RESULTS = 5
MAX_REDIRECTS = 5
MAX_OUTPUT_TEXT_CHARS = 200_000


def _default_output_dir() -> Path:
    """Resolve a writable output directory (uses /tmp on Vercel serverless)."""
    explicit = os.environ.get("OUTPUT_DIR", "").strip()
    if explicit:
        return Path(explicit)
    if os.environ.get("VERCEL"):
        return Path(tempfile.gettempdir()) / "placement_autopilot_outputs"
    return Path("outputs")


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings derived from environment variables and safe defaults."""

    model_primary: str = MODEL_PRIMARY
    model_fallback: str = MODEL_FALLBACK
    max_steps: int = MAX_AGENT_STEPS
    max_search_calls: int = MAX_SEARCH_CALLS
    time_budget_seconds: float = TIME_BUDGET_SECONDS
    critic_pass_threshold: int = CRITIC_PASS_THRESHOLD
    default_deadline_days: int = DEFAULT_DEADLINE_DAYS
    http_timeout_seconds: float = HTTP_TIMEOUT_SECONDS
    max_page_bytes: int = MAX_PAGE_BYTES
    max_page_text_chars: int = MAX_PAGE_TEXT_CHARS
    rate_limit_per_minute: int = RATE_LIMIT_RUNS_PER_MINUTE
    allowed_origins: tuple[str, ...] = DEFAULT_ALLOWED_ORIGINS
    output_dir: Path = Path("outputs")

    @property
    def gemini_model(self) -> str:
        """Alias for the primary Gemini model name."""
        return self.model_primary

    @property
    def fallback_gemini_model(self) -> str:
        """Alias for the fallback Gemini model name."""
        return self.model_fallback

    @classmethod
    def from_env(cls) -> Settings:
        """Load non-secret settings from environment variables."""
        primary = (
            os.environ.get("MODEL_PRIMARY", "").strip()
            or os.environ.get("GEMINI_MODEL", "").strip()
            or MODEL_PRIMARY
        )
        fallback = (
            os.environ.get("MODEL_FALLBACK", "").strip()
            or os.environ.get("GEMINI_FALLBACK_MODEL", "").strip()
            or MODEL_FALLBACK
        )
        raw_origins = os.environ.get("ALLOWED_ORIGINS", "").strip()
        origins_list = (
            [o.strip() for o in raw_origins.split(",") if o.strip()]
            if raw_origins
            else list(DEFAULT_ALLOWED_ORIGINS)
        )
        vercel_url = os.environ.get("VERCEL_URL", "").strip()
        if vercel_url:
            origins_list.append(f"https://{vercel_url}")
        return cls(
            model_primary=primary,
            model_fallback=fallback,
            allowed_origins=tuple(dict.fromkeys(origins_list)),
            output_dir=_default_output_dir(),
        )


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY strictly from environment variables.

    Raises:
        RuntimeError: If GEMINI_API_KEY is missing or empty.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY before starting a run."
        )
    return api_key
