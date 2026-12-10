"""Deterministic tests for AI10 FastAPI service, auth, rate limit, and fallback."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from ai_lab.ai10_app import create_app
from ai_lab.ai10_reliability import (
    CircuitBreaker,
    SlidingWindowRateLimiter,
    call_with_reliability,
)
from ai_lab.llm_client import LLMClient, build_openai_chat_payload


def test_health_auth_rate_limit_and_streaming() -> None:
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    app = create_app(rate_limiter=limiter, service_token="test-token")
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Missing API key rejected with 401
    unauth = client.post("/ask", json={"question": "Annual leave?", "user_id": "u1"})
    assert unauth.status_code == 401

    headers = {"X-API-Key": "test-token"}
    ok1 = client.post(
        "/ask",
        json={"question": "How many annual leave days?", "user_id": "u1"},
        headers=headers,
    )
    assert ok1.status_code == 200
    assert "hr_leave_policy" in ok1.json()["cited_chunks"][0]

    stream_resp = client.post(
        "/ask/stream",
        json={"question": "Home office stipend?", "user_id": "u1"},
        headers=headers,
    )
    assert stream_resp.status_code == 200
    assert "data:" in stream_resp.text

    # 3rd request for u1 trips SlidingWindowRateLimiter -> 429
    limited = client.post(
        "/ask", json={"question": "VPN SLA?", "user_id": "u1"}, headers=headers
    )
    assert limited.status_code == 429


def test_chaos_provider_500s_trigger_fallback_and_degradation() -> None:
    def _all_500(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream down"})

    failing_client = LLMClient(
        api_key="k", max_retries=1, transport=httpx.MockTransport(_all_500)
    )
    cb = CircuitBreaker(failure_threshold=2, recovery_seconds=30.0)
    degraded = call_with_reliability(
        failing_client,
        messages=[{"role": "user", "content": "Hello"}],
        circuit=cb,
        max_attempts=2,
        base_delay_s=0.0,
    )
    assert degraded.degraded is True
    assert cb.state == "open"

    # Primary 500s -> fallback succeeds
    def _primary_fail_fallback_ok(request: httpx.Request) -> httpx.Response:
        if "gemini-3.5-flash-lite" in request.content.decode("utf-8"):
            return httpx.Response(500, json={"error": "primary 500"})
        return httpx.Response(
            200, json=build_openai_chat_payload(content="Fallback answer ok.")
        )

    fb_client = LLMClient(
        api_key="k",
        max_retries=1,
        transport=httpx.MockTransport(_primary_fail_fallback_ok),
    )
    ok_res = call_with_reliability(
        fb_client,
        messages=[{"role": "user", "content": "Hello"}],
        max_attempts=1,
        base_delay_s=0.0,
    )
    assert ok_res.degraded is False
    assert ok_res.model_used == "gemini-flash-lite-latest"
