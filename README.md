# Placement Autopilot

An autonomous AI job-application and interview-preparation agent built for **Hackathon Challenge 1: Autonomous Systems**, engineered for **stateless Vercel Python Serverless** deployment.

Given a **job posting URL** and **candidate resume text**, Placement Autopilot autonomously reads the posting, researches company context, drafts all four tailored artifacts in a single structured-JSON call, self-critiques and revises its output, supports stateless deadline re-planning, and streams every decision step over Server-Sent Events (SSE) to an accessible web UI.

## Hackathon Challenge Fit — Challenge 1 (Autonomous Systems)

- **Fast goal-directed tool loop:** Uses Gemini function calling (`read_page`, `search_web`, `save_output`, `finish`) capped at **8 steps**, **2 web searches**, and **6,000 characters** per read page, plus a **35-second time budget** guard so runs finish cleanly under 45 seconds.
- **Single-call structured drafting & self-evaluation:** Generates all 4 deliverables (`company_brief`, `tailored_resume_summary`, `cover_email_draft`, `prep_plan`) in one JSON schema call, runs a critic pass (`1–10`), and if `score < 7`, revises once and re-scores.
- **Stateless re-planning & client-side approval:** Results live in the browser; `POST /update` accepts current deliverables + new `deadline_days` and streams updated SSE events without server memory. "Approve email" is handled cleanly on the client.
- **Resilience:** Retries transient Gemini `429`/`500`/`503`/timeout errors up to 4 times with exponential backoff + jitter (`1s`, `2s`, `4s`), falls back once from `MODEL_PRIMARY` (`gemini-3.5-flash-lite`) to `MODEL_FALLBACK` (`gemini-3.6-flash`), and preserves partial results on failure.

## Architecture

```text
Browser UI (public/index.html, styles.css, app.js)
   │  POST /run (SSE) · POST /update (SSE) · POST /approve · GET /health
   ▼
Vercel Serverless / FastAPI (api/index.py -> app/main.py)
   │  Stateless · X-Accel-Buffering: no · Rate limit (5/min/IP) · Security headers
   ▼
Autonomous Agent (app/agent.py)
   ├─► Research Loop (max 8 steps, max 2 searches, 35s budget, user/model roles)
   │     ├─ read_page(url)     (app/tools.py — SSRF-safe, 10s timeout, 6000 char cap)
   │     ├─ search_web(query)  (app/tools.py — Gemini Google Search grounding + JSON fallback)
   │     └─ finish(research_notes)
   ├─► Single Structured JSON Draft Call (Deliverables schema)
   └─► Critic (1-10) ─► Revise once if < 7 ─► Re-score
```

### Project Structure

- `api/index.py` — Vercel Python serverless entrypoint exposing `app`
- `vercel.json` — Routes `/run`, `/update`, `/approve`, `/health`, `/api/*` to `api/index.py` (`maxDuration: 60`)
- `public/` — Static vanilla HTML/CSS/JS frontend served at `/` (`textContent`-only rendering, ARIA tabs & `role="log"`)
- `app/config.py` — `MODEL_PRIMARY`, `MODEL_FALLBACK`, caps (`8` steps, `2` searches, `35s` budget, `6000` chars), env-only `GEMINI_API_KEY`
- `app/tools.py` — Sandboxed `read_page`, `search_web`, and `save_output`
- `app/agent.py` — Stateless agent loop, retry/fallback helper, single-call drafting, critic/revision
- `app/main.py` — Stateless FastAPI app, unbuffered SSE streaming, rate limiter, CORS, security headers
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

## Run Locally (Vercel Entrypoint)

```bash
uvicorn api.index:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in your browser (or http://127.0.0.1:8000/docs for Swagger UI).

## Test

```bash
pytest
```

All tests mock Gemini and external network calls so the full suite runs offline in ~2 seconds.

## Deploy to Vercel

1. **Import repo:** In the [Vercel Dashboard](https://vercel.com/new), click **Add New → Project** and import `placement-autopilot` from GitHub (`main` branch).
2. **Configure environment variable:** Under **Project Settings → Environment Variables**, add `GEMINI_API_KEY` with your Gemini API key (and optionally `MODEL_PRIMARY` / `MODEL_FALLBACK`).
3. **Deploy:** Click **Deploy**. Vercel automatically serves `public/` at `/` and routes `/run`, `/update`, `/approve`, `/health`, and `/api/*` to `api/index.py` per `vercel.json`. *(Note: `maxDuration` is set to `60` for Hobby/Pro compatibility; on Vercel Pro with Fluid Compute you can raise `maxDuration` in `vercel.json` up to `300`.)*

### Optional Docker Deploy

```bash
docker build -t placement-autopilot .
docker run -p 8080:8080 -e GEMINI_API_KEY="your-gemini-api-key" placement-autopilot
```
