"""Deterministic unit tests for AI09 tracing, caching, routing, and dashboard."""

from __future__ import annotations

from ai_lab.ai09_llmops import (
    PromptResponseCache,
    run_5_traced_rag_queries,
    run_optimization_benchmark,
)


def test_trace_collector_records_spans_and_slowest() -> None:
    collector, tids = run_5_traced_rag_queries(use_mock=True)
    assert len(tids) == 5
    # 3 spans per request: root rag_request, retrieval, llm
    assert len(collector.spans) == 15
    slowest = collector.slowest_span()
    assert slowest is not None
    assert slowest.latency_ms >= 0.0


def test_prompt_response_cache_and_optimization_dashboard() -> None:
    cache = PromptResponseCache()
    assert cache.get("gemini-3.5-flash-lite", "Hello") is None
    cache.put("gemini-3.5-flash-lite", "Hello", "Hi!", 10, 0.0001)
    assert cache.get("gemini-3.5-flash-lite", "hello") is not None
    assert cache.hits == 1 and cache.misses == 1

    dash = run_optimization_benchmark(use_mock=True)
    assert dash.success_rate_after >= dash.success_rate_before
    assert dash.cost_per_task_after < dash.cost_per_task_before
    assert dash.p95_latency_after_ms < dash.p95_latency_before_ms
    assert dash.cache_hit_rate > 0.0
