import asyncio
from typing import Any

import httpx

from ai_lab.config import LabSettings, load_settings

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class AsyncServiceClient:
    """Async HTTP client wrapper with configurable timeouts and retries."""

    def __init__(
        self,
        settings: LabSettings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.settings.api_key is not None:
            headers["Authorization"] = (
                f"Bearer {self.settings.api_key.get_secret_value()}"
            )

        self._client = httpx.AsyncClient(
            base_url=self.settings.api_base_url,
            timeout=self.settings.request_timeout_seconds,
            headers=headers,
            transport=transport,
        )

    async def __aenter__(self) -> "AsyncServiceClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx AsyncClient."""
        await self._client.aclose()

    async def get_json(self, path: str) -> dict[str, Any]:
        """Fetch JSON from path, retrying transient network and 5xx/429 errors."""
        last_error: Exception | None = None
        total_attempts = self.settings.max_retries + 1

        for attempt in range(total_attempts):
            try:
                response = await self._client.get(path)
                if response.status_code in _RETRYABLE_STATUS_CODES:
                    response.raise_for_status()
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object response")
                return data
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in _RETRYABLE_STATUS_CODES:
                    raise
                last_error = exc

            if (
                attempt < self.settings.max_retries
                and self.settings.retry_backoff_seconds > 0
            ):
                delay = self.settings.retry_backoff_seconds * (2**attempt)
                await asyncio.sleep(delay)

        assert last_error is not None
        raise last_error
