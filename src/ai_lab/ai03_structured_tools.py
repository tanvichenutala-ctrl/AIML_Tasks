"""AI03 Activity 2: Structured Outputs & Tool Calling.

Covers both evaluation checks:
1. Extract a Pydantic object (ExtractedTicket) from 20 tickets with validation-error
   retries (>= 95% valid pass bar).
2. Extract ExtractedInvoice and handle a get_exchange_rate(currency) tool-call
   round trip.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from ai_lab.llm_client import (
    LLMClient,
    build_openai_chat_payload,
    make_demo_mock_transport,
    strip_json_fences,
)
from ai_lab.ticket_classifier import DEFAULT_DATASET_PATH

Priority = Literal["Low", "Medium", "High", "Critical"]


@dataclass(frozen=True)
class TicketSample:
    """Structured ticket row loaded from data/tickets.csv."""

    ticket_id: str
    title: str
    description: str
    channel: str
    priority: str

    @property
    def text(self) -> str:
        """Combined text format matching Day 10 ticket_classifier.py."""
        return f"{self.title} | {self.description} | channel={self.channel}"


def load_ticket_samples(csv_path: Path = DEFAULT_DATASET_PATH) -> list[TicketSample]:
    """Load ticket records preserving CSV order for identical Day 10 splits."""
    rows: list[TicketSample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                TicketSample(
                    ticket_id=row["ticket_id"].strip(),
                    title=row["title"].strip(),
                    description=row["description"].strip(),
                    channel=row["channel"].strip(),
                    priority=row["priority"].strip(),
                )
            )
    return rows

EXCHANGE_RATES_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "INR": 0.012,
    "JPY": 0.0067,
}


class ExtractedTicket(BaseModel):
    """Structured triage fields extracted from a support ticket."""

    ticket_id: str = Field(min_length=2)
    category: str = Field(min_length=2)
    urgency_signals: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=5)
    predicted_priority: Priority


class ExtractedInvoice(BaseModel):
    """Structured invoice payload converted to USD via tool calling."""

    vendor: str = Field(min_length=2)
    invoice_number: str = Field(min_length=2)
    currency: str = Field(min_length=3, max_length=3)
    amount: float = Field(gt=0)
    amount_usd: float = Field(gt=0)


@dataclass(frozen=True)
class TicketExtractionSummary:
    """Batch extraction stats across 20 tickets."""

    total: int
    valid_count: int
    retried_count: int
    valid_rate: float
    total_cost_usd: float
    samples: list[ExtractedTicket]


def get_exchange_rate(currency: str) -> float:
    """Deterministic local tool returning USD conversion rate for a currency code."""
    code = currency.strip().upper()
    if code not in EXCHANGE_RATES_TO_USD:
        raise ValueError(f"Unsupported currency code: {code}")
    return EXCHANGE_RATES_TO_USD[code]


def extract_ticket_with_retry(
    client: LLMClient,
    ticket: TicketSample,
    *,
    model: str = "gemini-3.5-flash-lite",
    max_validation_retries: int = 2,
) -> tuple[ExtractedTicket | None, int, float]:
    """Extract ExtractedTicket, retrying by feeding ValidationError back to the LLM."""
    schema_hint = json.dumps(ExtractedTicket.model_json_schema())
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "Extract ticket fields as raw JSON matching this Pydantic schema: "
                f"{schema_hint}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"ticket_id: {ticket.ticket_id}\n"
                f"title: {ticket.title}\n"
                f"description: {ticket.description}\n"
                f"channel: {ticket.channel}"
            ),
        },
    ]

    total_cost = 0.0
    retries_used = 0
    for attempt in range(max_validation_retries + 1):
        resp = client.chat(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=220,
            response_format={"type": "json_object"},
        )
        total_cost += resp.usage.cost_usd
        raw_text = strip_json_fences(resp.content)
        try:
            parsed = ExtractedTicket.model_validate_json(raw_text)
            return parsed, retries_used, total_cost
        except (ValidationError, ValueError) as exc:
            if attempt >= max_validation_retries:
                return None, retries_used, total_cost
            retries_used += 1
            messages.append({"role": "assistant", "content": resp.content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed Pydantic validation with:\n"
                        f"{exc}\nFix the JSON and return ONLY valid JSON."
                    ),
                }
            )
    return None, retries_used, total_cost


def run_20_ticket_extraction(
    client: LLMClient,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    limit: int = 20,
    model: str = "gemini-3.5-flash-lite",
) -> TicketExtractionSummary:
    """Run Pydantic extraction with validation retries on 20 tickets."""
    tickets = load_ticket_samples(dataset_path)[:limit]
    extracted: list[ExtractedTicket] = []
    retried_count = 0
    total_cost = 0.0

    for ticket in tickets:
        item, retries, cost = extract_ticket_with_retry(client, ticket, model=model)
        total_cost += cost
        if retries > 0:
            retried_count += 1
        if item is not None:
            extracted.append(item)

    valid_rate = len(extracted) / len(tickets) if tickets else 0.0
    return TicketExtractionSummary(
        total=len(tickets),
        valid_count=len(extracted),
        retried_count=retried_count,
        valid_rate=valid_rate,
        total_cost_usd=round(total_cost, 8),
        samples=extracted,
    )


def run_invoice_tool_roundtrip(
    client: LLMClient,
    invoice_text: str,
    model: str = "gemini-3.5-flash-lite",
) -> tuple[ExtractedInvoice, list[str]]:
    """Run an LLM tool-calling loop with get_exchange_rate(currency)."""
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "get_exchange_rate",
                "description": (
                    "Get USD exchange rate for a 3-letter ISO currency code."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "currency": {
                            "type": "string",
                            "description": (
                                "3-letter currency code such as EUR, GBP, INR."
                            ),
                        }
                    },
                    "required": ["currency"],
                },
            },
        }
    ]
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "Extract invoice details, call get_exchange_rate to convert the "
                "amount to USD, then return ONLY JSON for ExtractedInvoice: "
                '{"vendor","invoice_number","currency","amount","amount_usd"}.'
            ),
        },
        {"role": "user", "content": invoice_text},
    ]

    trace: list[str] = []
    for _ in range(3):
        resp = client.chat(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=250,
            tools=tools,
        )
        if resp.tool_calls:
            assistant_calls = []
            tool_messages: list[dict[str, Any]] = []
            for tc in resp.tool_calls:
                args = json.loads(tc.arguments_json)
                if tc.name == "get_exchange_rate":
                    rate = get_exchange_rate(args["currency"])
                    trace.append(f"tool_call: {tc.name}({args['currency']}) -> {rate}")
                    tool_result = json.dumps(
                        {"currency": args["currency"], "rate_to_usd": rate}
                    )
                else:
                    tool_result = json.dumps({"error": f"Unknown tool {tc.name}"})
                call_entry: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments_json},
                }
                if tc.thought_signature:
                    call_entry["thought_signature"] = tc.thought_signature
                assistant_calls.append(call_entry)
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    }
                )
            messages.append(
                {"role": "assistant", "content": None, "tool_calls": assistant_calls}
            )
            messages.extend(tool_messages)
            continue

        cleaned = strip_json_fences(resp.content)
        return ExtractedInvoice.model_validate_json(cleaned), trace

    raise RuntimeError("Tool-calling loop did not produce ExtractedInvoice JSON.")


def _build_mock_client() -> LLMClient:
    """Mock client that simulates 1 intentional bad JSON requiring retry + tool call."""
    seen_ticket_attempts: dict[str, int] = {}

    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        messages = payload["messages"]

        # Tool round-trip branch
        if "tools" in payload:
            has_tool_reply = any(m.get("role") == "tool" for m in messages)
            if not has_tool_reply:
                return build_openai_chat_payload(
                    content="",
                    prompt_tokens=65,
                    completion_tokens=18,
                    tool_calls=[
                        {
                            "id": "call_fx_1",
                            "type": "function",
                            "function": {
                                "name": "get_exchange_rate",
                                "arguments": '{"currency": "EUR"}',
                            },
                        }
                    ],
                )
            return build_openai_chat_payload(
                content=json.dumps(
                    {
                        "vendor": "CloudHost GmbH",
                        "invoice_number": "INV-2026-042",
                        "currency": "EUR",
                        "amount": 250.0,
                        "amount_usd": 270.0,
                    }
                ),
                prompt_tokens=95,
                completion_tokens=36,
            )

        # Ticket extraction branch (simulate 1 validation error on T0002, then recover)
        first_user = messages[1]["content"]
        ticket_id = first_user.splitlines()[0].split(": ", 1)[1].strip()
        attempt = seen_ticket_attempts.get(ticket_id, 0)
        seen_ticket_attempts[ticket_id] = attempt + 1

        if ticket_id == "T0002" and attempt == 0:
            return build_openai_chat_payload(
                content='{"ticket_id": "T0002", "predicted_priority": "INVALID_TIER"}',
                prompt_tokens=70,
                completion_tokens=16,
            )

        title = first_user.splitlines()[1].split(": ", 1)[1].strip()
        lower = first_user.lower()
        priority: Priority = "Medium"
        if "outage" in lower or "gst" in lower or "warehouse" in lower:
            priority = "Critical"
        elif (
            "cannot log in" in lower
            or "wrong delivery" in lower
            or "delayed" in lower
        ):
            priority = "High"
        elif "dark mode" in lower or "footer" in lower:
            priority = "Low"

        return build_openai_chat_payload(
            content=json.dumps(
                {
                    "ticket_id": ticket_id,
                    "category": "Support",
                    "urgency_signals": ["urgent"] if "urgent" in lower else [],
                    "summary": f"Ticket: {title}",
                    "predicted_priority": priority,
                }
            ),
            prompt_tokens=80,
            completion_tokens=34,
        )

    return LLMClient(api_key="mock-key", transport=make_demo_mock_transport(_handler))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI03 Activity 2: Structured Outputs & Tools"
    )
    parser.add_argument(
        "--mock", action="store_true", help="Force deterministic mock mode"
    )
    args = parser.parse_args()

    use_mock = args.mock or not bool(os.getenv("GEMINI_API_KEY"))
    client = _build_mock_client() if use_mock else LLMClient()
    mode_label = "MOCK" if use_mock else "LIVE (GEMINI_API_KEY)"

    print(f"=== AI03 Activity 2A: 20-Ticket Pydantic Extraction [{mode_label}] ===")
    summary = run_20_ticket_extraction(client)
    print(
        f"Valid: {summary.valid_count}/{summary.total} "
        f"({summary.valid_rate:.1%}) | Retried: {summary.retried_count} | "
        f"Cost: ${summary.total_cost_usd:.8f}"
    )
    for sample in summary.samples[:3]:
        print(f"  - {sample.ticket_id} [{sample.predicted_priority}] {sample.summary}")

    print(
        f"\n=== AI03 Activity 2B: ExtractedInvoice + Tool Round Trip [{mode_label}] ==="
    )
    invoice, trace = run_invoice_tool_roundtrip(
        client,
        "Invoice INV-2026-042 from CloudHost GmbH for EUR 250.00.",
    )
    for step in trace:
        print(f"  {step}")
    print(f"  Validated Model: {invoice.model_dump_json()}")


if __name__ == "__main__":
    main()
