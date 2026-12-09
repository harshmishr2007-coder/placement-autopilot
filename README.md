# Placement Autopilot

An autonomous AI job-application and interview-preparation agent built for **Hackathon Challenge 1: Autonomous Systems**.

Given a **job posting URL** and **candidate resume text**, Placement Autopilot autonomously reads the posting, researches company context, drafts four tailored artifacts, self-critiques and revises its output, supports live mid-run deadline re-planning, and streams every decision step over Server-Sent Events (SSE) to an accessible web UI.

## Hackathon Challenge Fit — Challenge 1 (Autonomous Systems)

- **Goal-directed tool loop:** Uses Gemini function calling (`read_page`, `search_web`, `save_output`, `finish`) bounded to 12 steps (`search_web` capped at 3 calls per run).
- **Self-evaluation & revision:** Runs a critic pass scoring deliverables `1–10` with concrete weaknesses; if `score < 7`, revises once and re-scores.
- **Dynamic re-planning:** Accepts mid-run `"deadline changed to N days"` updates via `POST /update` and adapts the preparation schedule on the fly.
- **Resilience:** Retries transient Gemini `429`/`500`/`503`/timeout errors up to 4 times with exponential backoff + jitter (`1s`, `2s`, `4s`), falls back once from `MODEL_PRIMARY` to `MODEL_FALLBACK`, and preserves partial drafts on failure.
- **Human-in-the-loop approval:** Keeps generated cover emails marked `"Draft, not approved"` until explicitly approved via `POST /approve`.

## Architecture

```text
Browser UI (app/static/index.html, styles.css, app.js)
   │  POST /run (SSE) · POST /update · POST /approve · GET /health
   ▼
FastAPI Server (app/main.py)
   │  Security headers · Restricted CORS · Per-IP rate limit (5/min on /run)
   ▼
Autonomous Agent (app/agent.py)
   ├─► Gemini Function-Calling Loop (max 12 steps, roles: user/model)
   │     ├─ read_page(url)     (app/tools.py — SSRF-safe, 10s timeout, 512 KB cap)
   │     ├─ search_web(query)  (app/tools.py — Gemini Google Search grounding + JSON fallback)
   │     ├─ save_output(name)  (app/tools.py — path-traversal-safe output writer)
   │     └─ finish(...)
   ├─► Critic (1-10) ─► Revise once if < 7 ─► Re-score
   └─► Live SSE Event Stream (plan, tool_call, tool_result, retry, fallback, critic_score, replan)
```

### Project Files

- `app/config.py` — Model names (`MODEL_PRIMARY`, `MODEL_FALLBACK`), limits, and env-only `GEMINI_API_KEY` loading
- `app/tools.py` — Sandboxed `read_page`, `search_web`, and `save_output`
- `app/agent.py` — Gemini function-calling loop, retry/fallback helper, critic/revision, mid-run re-planning
- `app/main.py` — FastAPI app, SSE streaming, rate limiter, CORS, security headers, static mount at `/`
- `app/static/` — Accessible vanilla HTML/CSS/JS frontend (zero frameworks, `textContent`-only rendering)
- `tests/` — Unit and API integration tests with mocked Gemini and network calls

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements-dev.txt
```

Set `GEMINI_API_KEY` in your environment (never commit `.env` or API keys):

```powershell
$env:GEMINI_API_KEY = "your-gemini-api-key"
```

```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

Optional environment variables (see `.env.example`):
- `MODEL_PRIMARY` (default: `gemini-3.6-flash`)
- `MODEL_FALLBACK` (default: `gemini-3.5-flash-lite`)
- `ALLOWED_ORIGINS` (comma-separated CORS origins)
- `OUTPUT_DIR` (default: `outputs`)

## Run Locally

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser (or http://127.0.0.1:8000/docs for Swagger UI).

## Test

```bash
pytest
```

All tests mock Gemini and external network calls so the full suite runs offline in ~2 seconds.

## Deploy (Docker / Cloud Run)

Build and run the production container (non-root user on `PORT`, default `8080`):

```bash
docker build -t placement-autopilot .
docker run -p 8080:8080 -e GEMINI_API_KEY="your-gemini-api-key" placement-autopilot
```

Deploy directly to Google Cloud Run:

```bash
gcloud run deploy placement-autopilot \
  --source . \
  --platform managed \
  --allow-unauthenticated \
  --set-env-vars MODEL_PRIMARY=gemini-3.6-flash,MODEL_FALLBACK=gemini-3.5-flash-lite \
  --set-secrets GEMINI_API_KEY=GEMINI_API_KEY:latest
```
