# AI10 Lab Report & Runbook — Production-Ready AI Service

## 1. LLMOps Lifecycle Mapping
```text
data -> prompt/model versions -> evals -> deploy -> monitor -> feedback
```
- **Data:** `data/policies/*.md` & `data/tickets.csv` (versioned in Git, no PII/secrets).
- **Prompt & Model Versions:** `prompts/*.md` (`v1`, `v2`, `rag_qa_v1`) pinned with model IDs in `ai10_app.py`.
- **Evals:** CI gates in `.github/workflows/ci.yml` (`ruff`, `pytest`, `ai08_evals`, `ai08_security`).
- **Deploy:** FastAPI (`src/ai_lab/ai10_app.py`) containerized via `Dockerfile` + `docker-compose.yml` (keys injected via env vars).
- **Monitor:** OpenTelemetry-style JSONL trace logs (`artifacts/ai09_traces.jsonl`), `GET /health` circuit-breaker status, cost & p95 latency tracking.
- **Feedback:** Misclassified tickets & low-confidence RAG queries feed back into `prompts/` updates and labelled eval sets.

## 2. Reliability Controls (`src/ai_lab/ai10_reliability.py`)
- **Authentication & Rate Limiting:** `X-API-Key` header check (`401`) + per-user `SlidingWindowRateLimiter` (`429`).
- **Retries, Circuit Breaker & Fallback:** Exponential backoff with random jitter on `429`/`5xx`, `CircuitBreaker` (`closed -> open -> half_open`), automatic fallback (`gemini-3.5-flash-lite -> gemini-flash-lite-latest`), and graceful degradation message when all providers fail.

## 3. Incident Runbook (Alerts & Rollback)
- **Alert Triggers:**
  - `5xx / Error Rate > 2%` or `circuit_state == "open"` -> check upstream Gemini status, verify fallback model routing.
  - `p95 Latency > 3,000 ms` -> reduce `top_k` (`5 -> 3`), enable response cache, verify timeout settings.
  - `Cost Spike > 2x baseline` -> inspect `artifacts/ai09_traces.jsonl`, tighten `max_tokens` and rate limits.
  - `Eval / Security Gate Failure` -> block merge in CI.
- **Prompt / Model Rollback Procedure:**
  1. Revert `PROMPT_VERSION` (e.g. `rag_qa_v2 -> rag_qa_v1`) or model ID in `src/ai_lab/ai10_app.py` (or `git revert <commit>`).
  2. Run `uv run pytest -v` to confirm all eval + security gates pass.
  3. Rebuild container (`docker compose up -d --build`) and verify `GET /health` returns `"status": "ok"`.
