"""Shared LLM client for AI03 using httpx (Gemini v1beta REST API).

Uses Gemini's native /v1beta/models/{model}:generateContent endpoint for live calls
(with x-goog-api-key header) and supports injected httpx.BaseTransport mocks
for deterministic testing.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import BaseModel, Field

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

# Reference pricing (USD per 1M tokens) for cost accounting.
# Free-tier Gemini keys incur $0.00 actual billing up to quota limits,
# while standard list rates let us compute realistic cost/1k-ticket comparisons.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-flash-latest": (0.15, 0.60),
    "gemini-flash-lite-latest": (0.075, 0.30),
    "gpt-4o-mini": (0.15, 0.60),
}


class TokenUsage(BaseModel):
    """Token counts and computed USD cost for a single LLM call."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)


@dataclass(frozen=True)
class ToolCallResult:
    """Represents a tool/function call requested by the model."""

    id: str
    name: str
    arguments_json: str
    thought_signature: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from a chat completion request."""

    model: str
    content: str
    usage: TokenUsage
    latency_ms: float
    tool_calls: list[ToolCallResult]


def compute_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Compute USD cost from token counts and per-1M token rates."""
    input_rate, output_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    return round(
        (prompt_tokens / 1_000_000) * input_rate
        + (completion_tokens / 1_000_000) * output_rate,
        8,
    )


def _to_gemini_payload(
    *,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    response_format: dict[str, Any] | None,
    tools: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Convert OpenAI-style chat messages/tools into Gemini generateContent JSON."""
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []
    tool_id_to_name: dict[str, str] = {}

    for msg in messages:
        role = msg.get("role", "user")
        if role == "system":
            text = msg.get("content") or ""
            if text:
                system_parts.append({"text": str(text)})
            continue

        if role == "assistant":
            parts: list[dict[str, Any]] = []
            if msg.get("content"):
                parts.append({"text": str(msg["content"])})
            for tc in msg.get("tool_calls") or []:
                fn = tc["function"]
                tc_id = str(tc.get("id", ""))
                fn_name = str(fn["name"])
                if tc_id:
                    tool_id_to_name[tc_id] = fn_name
                args_raw = fn.get("arguments", "{}")
                args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                part_obj: dict[str, Any] = {
                    "functionCall": {"name": fn_name, "args": args}
                }
                if tc.get("thought_signature"):
                    part_obj["thoughtSignature"] = tc["thought_signature"]
                parts.append(part_obj)
            contents.append({"role": "model", "parts": parts})
            continue

        if role == "tool":
            tc_id = str(msg.get("tool_call_id", ""))
            fn_name = tool_id_to_name.get(tc_id, "tool")
            raw_content = msg.get("content") or "{}"
            resp_obj = (
                json.loads(raw_content)
                if isinstance(raw_content, str)
                else raw_content
            )
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": fn_name,
                                "response": resp_obj,
                            }
                        }
                    ],
                }
            )
            continue

        contents.append(
            {"role": "user", "parts": [{"text": str(msg.get("content") or "")}]}
        )

    generation_config: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
    }
    if response_format and response_format.get("type") == "json_object":
        generation_config["responseMimeType"] = "application/json"

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": generation_config,
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    if tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t["function"]["name"],
                        "description": t["function"].get("description", ""),
                        "parameters": t["function"].get("parameters", {}),
                    }
                    for t in tools
                ]
            }
        ]
    return payload


class LLMClient:
    """Minimal httpx-based Gemini REST client with retries and cost logging."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = GEMINI_BASE_URL,
        timeout_seconds: float = 60.0,
        max_retries: int = 5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        )
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._transport = transport

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send a chat request with retry on 429/5xx and timeouts."""
        if not self.api_key and self._transport is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or run with --mock."
            )

        if self._transport is not None:
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key or 'mock-key'}",
                "Content-Type": "application/json",
            }
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if response_format is not None:
                payload["response_format"] = response_format
            if tools is not None:
                payload["tools"] = tools
        else:
            url = f"{self.base_url}/models/{model}:generateContent"
            headers = {
                "x-goog-api-key": self.api_key,
                "Content-Type": "application/json",
            }
            payload = _to_gemini_payload(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                tools=tools,
            )

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            start = time.perf_counter()
            try:
                with httpx.Client(
                    timeout=self.timeout_seconds,
                    transport=self._transport,
                ) as client:
                    resp = client.post(url, headers=headers, json=payload)
                latency_ms = (time.perf_counter() - start) * 1000.0

                if resp.status_code in {429, 500, 502, 503, 504}:
                    if attempt < self.max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        if retry_after and retry_after.isdigit():
                            backoff = float(retry_after)
                        else:
                            backoff = 5.0 * (2 ** (attempt - 1))
                        if self._transport is None:
                            time.sleep(backoff)
                        continue
                    resp.raise_for_status()

                if resp.status_code >= 400:
                    detail = resp.text[:300].strip()
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} for model={model}: {detail}",
                        request=resp.request,
                        response=resp,
                    )
                data = resp.json()
                return self._parse_response(
                    model=model, data=data, latency_ms=latency_ms
                )
            except (
                httpx.TimeoutException,
                httpx.TransportError,
                httpx.HTTPStatusError,
            ) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise
                if self._transport is None:
                    time.sleep(0.25 * (2 ** (attempt - 1)))

        raise RuntimeError(f"LLM request failed after retries: {last_error}")

    @staticmethod
    def _parse_response(
        *,
        model: str,
        data: dict[str, Any],
        latency_ms: float,
    ) -> LLMResponse:
        if "candidates" in data:
            return LLMClient._parse_gemini_response(
                model=model, data=data, latency_ms=latency_ms
            )

        choice = data["choices"][0]
        message = choice.get("message", {})
        content = message.get("content") or ""
        raw_calls = message.get("tool_calls") or []
        tool_calls = [
            ToolCallResult(
                id=str(tc.get("id", "")),
                name=str(tc["function"]["name"]),
                arguments_json=str(tc["function"].get("arguments", "{}")),
            )
            for tc in raw_calls
        ]

        raw_usage = data.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens", 0))
        completion_tokens = int(raw_usage.get("completion_tokens", 0))
        total_tokens = int(
            raw_usage.get("total_tokens", prompt_tokens + completion_tokens)
        )
        cost = compute_cost_usd(model, prompt_tokens, completion_tokens)

        return LLMResponse(
            model=model,
            content=content,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost_usd=cost,
            ),
            latency_ms=round(latency_ms, 2),
            tool_calls=tool_calls,
        )

    @staticmethod
    def _parse_gemini_response(
        *,
        model: str,
        data: dict[str, Any],
        latency_ms: float,
    ) -> LLMResponse:
        candidate = data["candidates"][0]
        parts = candidate.get("content", {}).get("parts") or []
        text_chunks: list[str] = []
        tool_calls: list[ToolCallResult] = []
        for idx, part in enumerate(parts, start=1):
            if "text" in part:
                text_chunks.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCallResult(
                        id=f"call_{idx}",
                        name=str(fc["name"]),
                        arguments_json=json.dumps(fc.get("args") or {}),
                        thought_signature=part.get("thoughtSignature"),
                    )
                )

        usage_meta = data.get("usageMetadata") or {}
        prompt_tokens = int(usage_meta.get("promptTokenCount", 0))
        completion_tokens = int(usage_meta.get("candidatesTokenCount", 0))
        total_tokens = int(
            usage_meta.get("totalTokenCount", prompt_tokens + completion_tokens)
        )
        cost = compute_cost_usd(model, prompt_tokens, completion_tokens)

        return LLMResponse(
            model=model,
            content="\n".join(text_chunks).strip(),
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost_usd=cost,
            ),
            latency_ms=round(latency_ms, 2),
            tool_calls=tool_calls,
        )


def strip_json_fences(text: str) -> str:
    """Strip optional markdown ```json fences around model JSON output."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def build_openai_chat_payload(
    *,
    content: str = "",
    prompt_tokens: int = 50,
    completion_tokens: int = 20,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Helper to build a valid OpenAI-compatible JSON response body for mocks/tests."""
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def make_demo_mock_transport(handler: Any) -> httpx.MockTransport:
    """Wrap a callable(payload_dict) -> dict into an httpx.MockTransport."""

    def _handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        resp_json = handler(body)
        return httpx.Response(200, json=resp_json)

    return httpx.MockTransport(_handle)


def list_available_gemini_models(api_key: str) -> list[str]:
    """Query Gemini's /v1beta/models endpoint to see models enabled for a key."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
    return [
        str(m["name"]).removeprefix("models/")
        for m in data.get("models", [])
        if "generateContent" in (m.get("supportedGenerationMethods") or [])
    ]
