"""AI03 Activity 1: LLM API Fundamentals.

Demonstrates calling 2 models (gemini-2.5-flash and gemini-2.5-flash-lite),
logging prompt/completion/total tokens, latency, and computed USD cost, plus
comparing temperature=0.0 vs temperature=1.0.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any

from ai_lab.llm_client import (
    LLMClient,
    LLMResponse,
    build_openai_chat_payload,
    list_available_gemini_models,
    make_demo_mock_transport,
)

DEFAULT_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite")


@dataclass(frozen=True)
class ModelCallLog:
    """Logged telemetry for a single model + temperature invocation."""

    model: str
    temperature: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float
    preview: str


def run_fundamentals(
    client: LLMClient,
    models: tuple[str, ...] = DEFAULT_MODELS,
    temperatures: tuple[float, ...] = (0.0, 1.0),
) -> list[ModelCallLog]:
    """Call each model across the requested temperatures and record telemetry."""
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a concise support engineering assistant.",
        },
        {
            "role": "user",
            "content": (
                "In two short sentences, explain why we benchmark a TF-IDF "
                "baseline before calling an LLM for ticket triage."
            ),
        },
    ]

    logs: list[ModelCallLog] = []
    for model in models:
        for temp in temperatures:
            resp: LLMResponse = client.chat(
                model=model,
                messages=messages,
                temperature=temp,
                max_tokens=512,
            )
            logs.append(
                ModelCallLog(
                    model=resp.model,
                    temperature=temp,
                    prompt_tokens=resp.usage.prompt_tokens,
                    completion_tokens=resp.usage.completion_tokens,
                    total_tokens=resp.usage.total_tokens,
                    latency_ms=resp.latency_ms,
                    cost_usd=resp.usage.cost_usd,
                    preview=resp.content.strip().replace("\n", " "),
                )
            )
    return logs


def _build_mock_client() -> LLMClient:
    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        model = payload["model"]
        temp = float(payload.get("temperature", 0.0))
        if temp == 0.0:
            text = (
                f"[{model} temp=0.0] A TF-IDF baseline is fast, deterministic, and "
                "nearly free to run. It sets a clear accuracy floor so we only pay "
                "LLM latency and token costs when accuracy improves."
            )
        else:
            text = (
                f"[{model} temp=1.0] Starting with TF-IDF gives us an instant, "
                "low-cost reference point. We can then measure whether an LLM's "
                "extra reasoning justifies higher latency and token spend."
            )
        return build_openai_chat_payload(
            content=text,
            prompt_tokens=42,
            completion_tokens=38 if model == "gemini-3.5-flash" else 34,
        )

    return LLMClient(api_key="mock-key", transport=make_demo_mock_transport(_handler))


def main() -> None:
    parser = argparse.ArgumentParser(description="AI03 Activity 1: LLM Fundamentals")
    parser.add_argument(
        "--mock", action="store_true", help="Force deterministic mock mode"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Two model IDs to compare",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List Gemini models enabled for GEMINI_API_KEY and exit",
    )
    args = parser.parse_args()

    api_key = os.getenv("GEMINI_API_KEY", "")
    if args.list_models:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        for name in list_available_gemini_models(api_key):
            print(name)
        return

    use_mock = args.mock or not bool(api_key)
    client = _build_mock_client() if use_mock else LLMClient(api_key=api_key)
    mode_label = "MOCK" if use_mock else "LIVE (GEMINI_API_KEY)"

    print(f"=== AI03 Activity 1: LLM API Fundamentals [{mode_label}] ===")
    logs = run_fundamentals(client, models=tuple(args.models))
    for row in logs:
        print(
            f"- model={row.model:<21} temp={row.temperature:<3} "
            f"tokens={row.prompt_tokens}+{row.completion_tokens}={row.total_tokens:<3} "
            f"latency={row.latency_ms:>6.2f}ms cost=${row.cost_usd:.8f}"
        )
        print(f"  output: {row.preview}")


if __name__ == "__main__":
    main()
