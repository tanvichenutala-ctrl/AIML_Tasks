import asyncio

import httpx
import pytest
from pydantic import SecretStr

from ai_lab.client import AsyncServiceClient
from ai_lab.config import LabSettings


def _make_settings(max_retries: int = 2) -> LabSettings:
    return LabSettings(
        _env_file=None,
        api_base_url="https://mock.local",
        api_key=SecretStr("test-token"),
        request_timeout_seconds=1.0,
        max_retries=max_retries,
        retry_backoff_seconds=0.0,
    )


def test_client_returns_json_and_sends_auth_header() -> None:
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"status": "ok"})

    async def run() -> dict[str, object]:
        transport = httpx.MockTransport(handler)
        async with AsyncServiceClient(_make_settings(), transport=transport) as client:
            return await client.get_json("/health")

    payload = asyncio.run(run())
    assert payload == {"status": "ok"}
    assert seen_auth == ["Bearer test-token"]


def test_client_retries_transient_503_then_succeeds() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json={"ok": True})

    async def run() -> dict[str, object]:
        transport = httpx.MockTransport(handler)
        async with AsyncServiceClient(
            _make_settings(max_retries=2), transport=transport
        ) as client:
            return await client.get_json("/items")

    payload = asyncio.run(run())
    assert payload == {"ok": True}
    assert attempts == 3


def test_client_retries_timeout_then_succeeds() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        return httpx.Response(200, json={"recovered": True})

    async def run() -> dict[str, object]:
        transport = httpx.MockTransport(handler)
        async with AsyncServiceClient(
            _make_settings(max_retries=1), transport=transport
        ) as client:
            return await client.get_json("/slow")

    payload = asyncio.run(run())
    assert payload == {"recovered": True}
    assert attempts == 2


def test_client_does_not_retry_404() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, json={"error": "not found"})

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with AsyncServiceClient(
            _make_settings(max_retries=2), transport=transport
        ) as client:
            await client.get_json("/missing")

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(run())
    assert attempts == 1


def test_client_raises_after_exhausting_retries() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"error": "server error"})

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with AsyncServiceClient(
            _make_settings(max_retries=2), transport=transport
        ) as client:
            await client.get_json("/fail")

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(run())
    assert attempts == 3
