"""AI10 Reliability Engineering: Backoff+Jitter, Circuit Breaker, Fallback, Rate Limit.

Demonstrates:
1. Exponential backoff with jitter on 429/5xx errors.
2. Circuit breaker opening after repeated provider 500s.
3. Primary -> fallback model routing + graceful degradation message.
4. Per-user sliding-window rate limiting + chaos test.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import httpx

from ai_lab.llm_client import LLMClient, build_openai_chat_payload


class RateLimitExceededError(Exception):
    """Raised when a user exceeds the per-window request limit."""


class SlidingWindowRateLimiter:
    """Per-user sliding-window rate limiter."""

    def __init__(self, max_requests: int = 10, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check_and_record(self, user_id: str) -> None:
        now = time.monotonic()
        q = self._hits[user_id]
        cutoff = now - self.window_seconds
        while q and q[0] < cutoff:
            q.popleft()
        if len(q) >= self.max_requests:
            raise RateLimitExceededError(
                f"Rate limit exceeded for '{user_id}' "
                f"({self.max_requests}/{self.window_seconds:.0f}s)."
            )
        q.append(now)


@dataclass
class CircuitBreaker:
    """Simple 3-state circuit breaker (closed -> open -> half_open)."""

    failure_threshold: int = 3
    recovery_seconds: float = 30.0
    failures: int = 0
    opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        if (time.monotonic() - self.opened_at) >= self.recovery_seconds:
            return "half_open"
        return "open"

    def allow_request(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic()


@dataclass(frozen=True)
class ReliableCallResult:
    """Outcome of a reliability-wrapped LLM call."""

    content: str
    model_used: str
    degraded: bool
    attempts: int
    retry_logs: list[str] = field(default_factory=list)


def call_with_reliability(
    client: LLMClient,
    *,
    messages: list[dict[str, Any]],
    primary_model: str = "gemini-3.5-flash-lite",
    fallback_model: str = "gemini-flash-lite-latest",
    circuit: CircuitBreaker | None = None,
    max_attempts: int = 3,
    base_delay_s: float = 0.01,
    sleep_fn: Any = time.sleep,
) -> ReliableCallResult:
    """Invoke LLM with jittered exponential backoff, fallback, and degradation."""
    cb = circuit or CircuitBreaker()
    retry_logs: list[str] = []

    if not cb.allow_request():
        return ReliableCallResult(
            content=(
                "Service temporarily degraded (circuit open). "
                "Please try again shortly or contact IT Helpdesk."
            ),
            model_used="graceful_degradation",
            degraded=True,
            attempts=0,
            retry_logs=["Circuit breaker OPEN: skipped provider call."],
        )

    total_attempts = 0
    for model in (primary_model, fallback_model):
        for attempt in range(1, max_attempts + 1):
            total_attempts += 1
            try:
                resp = client.chat(
                    model=model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=200,
                )
                cb.record_success()
                return ReliableCallResult(
                    content=resp.content.strip(),
                    model_used=model,
                    degraded=False,
                    attempts=total_attempts,
                    retry_logs=retry_logs,
                )
            except (httpx.HTTPStatusError, httpx.TimeoutException, RuntimeError) as exc:
                cb.record_failure()
                jitter = round(random.uniform(0.0, base_delay_s), 4)
                delay = round(base_delay_s * (2 ** (attempt - 1)) + jitter, 4)
                retry_logs.append(
                    f"model={model} attempt={attempt} failed ({exc}); "
                    f"backoff+jitter={delay}s"
                )
                if attempt < max_attempts:
                    sleep_fn(delay)

    return ReliableCallResult(
        content=(
            "Unable to reach AI model after retries and fallback. "
            "Showing safe fallback: please check policy docs or open a helpdesk ticket."
        ),
        model_used="graceful_degradation",
        degraded=True,
        attempts=total_attempts,
        retry_logs=retry_logs,
    )


def run_chaos_demo() -> None:
    """Simulate 429 rate limits and provider 500s to verify resilience."""
    attempts = 0

    def _chaos_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = request.content.decode("utf-8")
        if "gemini-3.5-flash-lite" in body:
            code = 429 if attempts == 1 else 500
            return httpx.Response(code, json={"error": f"Simulated {code}"})
        return httpx.Response(
            200,
            json=build_openai_chat_payload(
                content="Fallback succeeded: Employees receive 20 days annual leave."
            ),
        )

    client = LLMClient(
        api_key="chaos-key",
        max_retries=1,
        transport=httpx.MockTransport(_chaos_handler),
    )
    cb = CircuitBreaker(failure_threshold=5, recovery_seconds=30.0)
    res = call_with_reliability(
        client,
        messages=[{"role": "user", "content": "How many annual leave days?"}],
        circuit=cb,
        base_delay_s=0.005,
    )
    print("=== AI10 Chaos Test (Simulated 429 + Provider 500s -> Fallback) ===")
    for line in res.retry_logs:
        print(f"  [RETRY] {line}")
    print(
        f"  Result: model={res.model_used} degraded={res.degraded} "
        f"attempts={res.attempts}"
    )
    print(f"  Answer: {res.content}")


if __name__ == "__main__":
    run_chaos_demo()
