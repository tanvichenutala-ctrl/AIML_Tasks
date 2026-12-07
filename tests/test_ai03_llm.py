"""Deterministic unit tests for AI03 activities and lab."""

from __future__ import annotations

import json
from typing import Any

import httpx
from sklearn.model_selection import train_test_split

from ai_lab.ai03_lab_eval import (
    evaluate_llm_variant,
    evaluate_ml_baseline_on_subset,
    format_comparison_table,
)
from ai_lab.ai03_llm_fundamentals import run_fundamentals
from ai_lab.ai03_prompt_templates import (
    DynamicFewShotSelector,
    classify_with_template,
    load_prompt_template,
)
from ai_lab.ai03_structured_tools import (
    load_ticket_samples,
    run_20_ticket_extraction,
    run_invoice_tool_roundtrip,
)
from ai_lab.llm_client import (
    LLMClient,
    build_openai_chat_payload,
    compute_cost_usd,
    make_demo_mock_transport,
)
from ai_lab.ticket_classifier import DEFAULT_DATASET_PATH


def test_fundamentals_logs_two_models_tokens_and_cost() -> None:
    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        return build_openai_chat_payload(
            content=f"Reply for {payload['model']} temp={payload['temperature']}",
            prompt_tokens=100,
            completion_tokens=50,
        )

    client = LLMClient(api_key="test-key", transport=make_demo_mock_transport(_handler))
    logs = run_fundamentals(client)

    assert len(logs) == 4  # 2 models x 2 temperatures
    assert {row.model for row in logs} == {"gemini-3.5-flash", "gemini-3.5-flash-lite"}
    for row in logs:
        assert row.total_tokens == row.prompt_tokens + row.completion_tokens
        assert row.cost_usd == compute_cost_usd(row.model, 100, 50)
        assert row.latency_ms >= 0.0


def test_20_ticket_extraction_retries_on_validation_error() -> None:
    attempts: dict[str, int] = {}

    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        first_user = payload["messages"][1]["content"]
        ticket_id = first_user.splitlines()[0].split(": ", 1)[1].strip()
        count = attempts.get(ticket_id, 0)
        attempts[ticket_id] = count + 1

        if ticket_id == "T0001" and count == 0:
            # Invalid JSON for Pydantic (missing required fields & bad priority)
            return build_openai_chat_payload(content='{"ticket_id": "T0001"}')

        return build_openai_chat_payload(
            content=json.dumps(
                {
                    "ticket_id": ticket_id,
                    "category": "Support",
                    "urgency_signals": [],
                    "summary": f"Summary for {ticket_id}",
                    "predicted_priority": "Medium",
                }
            )
        )

    client = LLMClient(api_key="test-key", transport=make_demo_mock_transport(_handler))
    summary = run_20_ticket_extraction(
        client, dataset_path=DEFAULT_DATASET_PATH, limit=20
    )

    assert summary.total == 20
    assert summary.valid_count == 20
    assert summary.valid_rate >= 0.95
    assert summary.retried_count == 1


def test_invoice_tool_call_roundtrip() -> None:
    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        messages = payload["messages"]
        if not any(m.get("role") == "tool" for m in messages):
            return build_openai_chat_payload(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_exchange_rate",
                            "arguments": '{"currency": "GBP"}',
                        },
                    }
                ]
            )
        return build_openai_chat_payload(
            content=json.dumps(
                {
                    "vendor": "UK Hosting Ltd",
                    "invoice_number": "INV-99",
                    "currency": "GBP",
                    "amount": 100.0,
                    "amount_usd": 127.0,
                }
            )
        )

    client = LLMClient(api_key="test-key", transport=make_demo_mock_transport(_handler))
    invoice, trace = run_invoice_tool_roundtrip(client, "UK Hosting Ltd INV-99 GBP 100")

    assert trace == ["tool_call: get_exchange_rate(GBP) -> 1.27"]
    assert invoice.currency == "GBP"
    assert invoice.amount_usd == 127.0


def test_versioned_templates_and_dynamic_few_shot_selector() -> None:
    samples = load_ticket_samples(DEFAULT_DATASET_PATH)
    train_samples, test_samples = train_test_split(
        samples,
        test_size=0.25,
        random_state=42,
        stratify=[s.priority for s in samples],
    )
    train_ids = {s.ticket_id for s in train_samples}
    selector = DynamicFewShotSelector(train_samples)

    v1 = load_prompt_template("v1")
    v2 = load_prompt_template("v2")
    assert v1.version == "v1"
    assert v2.version == "v2"
    assert v1.system_prompt != v2.system_prompt

    query = test_samples[0]
    chosen = selector.select(query, k=3)
    assert len(chosen) == 3
    # Ensure zero leakage from the test split
    assert all(ex.ticket_id in train_ids for ex in chosen)

    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        return build_openai_chat_payload(
            content=json.dumps({"priority": query.priority, "reason": "Matched rules."})
        )

    client = LLMClient(api_key="test-key", transport=make_demo_mock_transport(_handler))
    pred, _, _ = classify_with_template(client, v2, query, chosen)
    assert pred.priority == query.priority


def test_lab_eval_handles_retries_and_builds_comparison_table() -> None:
    call_count = 0

    def _transport_fn(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][1]["content"]
        ticket_block = user_msg.split("<ticket>")[-1].lower()
        prio = (
            "Low"
            if "footer" in ticket_block or "dark mode" in ticket_block
            else "Medium"
        )
        return httpx.Response(
            200,
            json=build_openai_chat_payload(
                content=json.dumps({"priority": prio, "reason": "ok"}),
                prompt_tokens=150,
                completion_tokens=20,
            ),
        )

    client = LLMClient(
        api_key="test-key",
        max_retries=3,
        transport=httpx.MockTransport(_transport_fn),
    )
    ml_row, train_samples, test_slice = evaluate_ml_baseline_on_subset(limit=10)
    template = load_prompt_template("v2")
    selector = DynamicFewShotSelector(train_samples)

    zero_row = evaluate_llm_variant(
        name="Zero-Shot LLM",
        client=client,
        template=template,
        test_tickets=test_slice,
        selector=None,
        few_shot_k=0,
    )
    few_row = evaluate_llm_variant(
        name="Few-Shot LLM",
        client=client,
        template=template,
        test_tickets=test_slice,
        selector=selector,
        few_shot_k=3,
    )

    table = format_comparison_table([ml_row, zero_row, few_row])
    assert "ML Baseline (TF-IDF + LR)" in table
    assert "Zero-Shot LLM" in table
    assert "Few-Shot LLM" in table
    assert zero_row.samples_evaluated == 10
    assert few_row.samples_evaluated == 10
    assert zero_row.errors == 0
