# AI09 Mini-Project 2 Report — Tool-Using Agent with Evals, Tracing & Optimization

## 1. Observability & OpenTelemetry-Style Trace Tree (`src/ai_lab/ai09_llmops.py`)
Each RAG/Agent request records parent-child spans (`trace_id`, `span_id`, `parent_span_id`, `latency_ms`, `model`, `tokens`, `cost_usd`) to `artifacts/ai09_traces.jsonl`:

```text
rag_request (root span, trace_id=71e9c849, 43.402 ms)
├── retrieval.bm25_embed (chunk_id=hr_leave_policy#0)
└── llm.generate (model=gemini-3.5-flash-lite, cost=$0.00000975)
```
- **5-Query Trace Summary:** `15` spans recorded across `5` traces (`Slowest span` & `Most expensive trace` flagged automatically).

## 2. Cost & Latency Optimizations
1. **Model Routing (`route_model_tier`):** Routes routine single-intent helpdesk lookups to `gemini-3.5-flash-lite` (`$0.075/$0.30` per 1M) instead of `gemini-3.5-flash` (`$0.15/$0.60` per 1M).
2. **Prompt / Response Caching (`PromptResponseCache`):** Reuses SHA-256 cached answers on repeated/static-prefix queries (`25.0%` cache hit rate on 20-query workload), dropping repeated-query cost to `$0.00` and latency to sub-millisecond.

## 3. LLMOps Dashboard (Before vs. After, `--mock`)
| Metric | Before (Uncached `flash`) | After (Routing + Cache) | Change |
|---|---:|---:|---|
| **Task Success Rate (15 tasks)** | `100.0%` | `100.0%` | `0.0%` (no quality drop) |
| **Cost / Task** | `$0.00008700` | `$0.00002475` | **`-71.6%`** |
| **p95 Latency** | `18.25 ms` | `4.18 ms` | **`-77.1%`** |
| **Cache Hit Rate** | `0.0%` | `25.0%` | `+25.0%` |
| **Monthly Cost @ 1,000 queries/day** | **`$2.61/mo`** | **`$0.74/mo`** | **`-71.6%`** |

- **CI & Verification:** `ruff` (`All checks passed!`), `pytest` (`41 passed`, including AI08 eval + red-team security gates).
