"""AI03 Activity 4 Lab: LLM Ticket Classifier vs Day 10 ML Baseline.

Compares:
1. Day 10 ML Baseline (TF-IDF + LogisticRegression)
2. Zero-Shot LLM (versioned prompt template v2, 0 examples)
3. Few-Shot LLM (versioned prompt template v2, dynamic top-3 train examples)

Evaluated on the exact same stratified 200-ticket test split (seed=42) of
data/tickets.csv, reporting Accuracy, Macro-F1, Cost per 1k tickets, and p95 latency.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from pydantic import ValidationError
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from ai_lab.ai03_prompt_templates import (
    DynamicFewShotSelector,
    LoadedPromptTemplate,
    classify_with_template,
    load_prompt_template,
)
from ai_lab.ai03_structured_tools import TicketSample, load_ticket_samples
from ai_lab.llm_client import (
    LLMClient,
    build_openai_chat_payload,
    make_demo_mock_transport,
)
from ai_lab.ticket_classifier import (
    DEFAULT_DATASET_PATH,
    PRIORITY_LABELS,
    train_and_evaluate_baseline,
)


@dataclass(frozen=True)
class VariantEvalRow:
    """Comparison metrics for one classifier variant."""

    name: str
    samples_evaluated: int
    accuracy: float
    macro_f1: float
    cost_per_1k_usd: float
    p95_latency_ms: float
    errors: int


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, 95))


def evaluate_llm_variant(
    *,
    name: str,
    client: LLMClient,
    template: LoadedPromptTemplate,
    test_tickets: list[TicketSample],
    selector: DynamicFewShotSelector | None,
    few_shot_k: int,
    model: str = "gemini-3.5-flash-lite",
) -> VariantEvalRow:
    """Evaluate zero-shot (selector=None) or few-shot LLM on test_tickets."""
    y_true: list[str] = []
    y_pred: list[str] = []
    latencies: list[float] = []
    total_cost = 0.0
    errors = 0

    for ticket in test_tickets:
        y_true.append(ticket.priority)
        examples = selector.select(ticket, k=few_shot_k) if selector is not None else []
        try:
            pred, latency_ms, cost_usd = classify_with_template(
                client=client,
                template=template,
                ticket=ticket,
                examples=examples,
                model=model,
            )
            y_pred.append(pred.priority)
            latencies.append(latency_ms)
            total_cost += cost_usd
        except (ValidationError, ValueError, RuntimeError):
            errors += 1
            y_pred.append("Medium")  # safe fallback on malformed response

    n = len(test_tickets)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            labels=list(PRIORITY_LABELS),
            average="macro",
            zero_division=0,
        )
    )
    cost_per_1k = (total_cost / n) * 1000.0 if n else 0.0
    return VariantEvalRow(
        name=name,
        samples_evaluated=n,
        accuracy=round(acc, 4),
        macro_f1=round(macro_f1, 4),
        cost_per_1k_usd=round(cost_per_1k, 4),
        p95_latency_ms=round(_p95(latencies), 2),
        errors=errors,
    )


def evaluate_ml_baseline_on_subset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    limit: int | None = None,
) -> tuple[VariantEvalRow, list[TicketSample], list[TicketSample]]:
    """Run Day 10 TF-IDF + LogisticRegression baseline and time inference latency."""
    samples = load_ticket_samples(dataset_path)
    train_samples, test_samples = train_test_split(
        samples,
        test_size=0.25,
        random_state=42,
        stratify=[s.priority for s in samples],
    )
    baseline = train_and_evaluate_baseline(dataset_path=dataset_path, seed=42)
    pipeline = joblib.load(baseline.model_path)

    eval_slice = test_samples[:limit] if limit is not None else test_samples
    latencies: list[float] = []
    preds: list[str] = []
    for ticket in eval_slice:
        t0 = time.perf_counter()
        preds.append(str(pipeline.predict([ticket.text])[0]))
        latencies.append((time.perf_counter() - t0) * 1000.0)

    y_true = [t.priority for t in eval_slice]
    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(
        f1_score(
            y_true,
            preds,
            labels=list(PRIORITY_LABELS),
            average="macro",
            zero_division=0,
        )
    )
    row = VariantEvalRow(
        name="ML Baseline (TF-IDF + LR)",
        samples_evaluated=len(eval_slice),
        accuracy=round(acc, 4),
        macro_f1=round(macro_f1, 4),
        cost_per_1k_usd=0.0,
        p95_latency_ms=round(_p95(latencies), 3),
        errors=0,
    )
    return row, train_samples, eval_slice


def _build_mock_client() -> LLMClient:
    """Deterministic mock simulating realistic zero-shot vs few-shot behaviour."""

    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        user_msg = payload["messages"][1]["content"]
        has_examples = '<example index="1">' in user_msg
        ticket_block = user_msg.split("<ticket>")[-1].lower()

        if (
            "gst" in ticket_block
            or "warehouse" in ticket_block
            or "outage" in ticket_block
        ):
            priority = "Critical"
        elif (
            "cannot log in" in ticket_block
            or "delivery date" in ticket_block
            or "confirmation emails" in ticket_block
            or "profile photo" in ticket_block
        ):
            priority = "High"
        elif "footer" in ticket_block or "dark mode" in ticket_block:
            priority = "Low"
        elif "report export" in ticket_block:
            priority = "High" if has_examples else "Medium"
        else:
            priority = "Medium"

        return build_openai_chat_payload(
            content=json.dumps({"priority": priority, "reason": "Mock triage"}),
            prompt_tokens=410 if has_examples else 155,
            completion_tokens=22,
        )

    return LLMClient(api_key="mock-key", transport=make_demo_mock_transport(_handler))


def format_comparison_table(rows: list[VariantEvalRow]) -> str:
    """Render a Markdown/CLI comparison table matching AI03 lab requirements."""
    header = (
        "| Variant | N | Accuracy | Macro-F1 | Cost / 1k ($) "
        "| p95 Latency (ms) | Errors |\n"
        "|---|---:|---:|---:|---:|---:|---:|"
    )
    body = [
        f"| {r.name} | {r.samples_evaluated} | {r.accuracy:.4f} | "
        f"{r.macro_f1:.4f} | ${r.cost_per_1k_usd:.4f} | "
        f"{r.p95_latency_ms:.2f} | {r.errors} |"
        for r in rows
    ]
    return "\n".join([header, *body])


def main() -> None:
    parser = argparse.ArgumentParser(description="AI03 Lab: LLM vs ML Baseline")
    parser.add_argument(
        "--mock", action="store_true", help="Force deterministic mock mode"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional test subset size (defaults to all 200 test tickets)",
    )
    parser.add_argument(
        "--model",
        default="gemini-3.5-flash-lite",
        help="Gemini model name for live runs",
    )
    args = parser.parse_args()

    use_mock = args.mock or not bool(os.getenv("GEMINI_API_KEY"))
    client = _build_mock_client() if use_mock else LLMClient()
    mode_label = "MOCK" if use_mock else f"LIVE ({args.model})"

    ml_row, train_samples, test_slice = evaluate_ml_baseline_on_subset(limit=args.limit)
    template = load_prompt_template("v2")
    selector = DynamicFewShotSelector(train_samples)

    zero_shot_row = evaluate_llm_variant(
        name=f"Zero-Shot LLM ({args.model})",
        client=client,
        template=template,
        test_tickets=test_slice,
        selector=None,
        few_shot_k=0,
        model=args.model,
    )
    few_shot_row = evaluate_llm_variant(
        name=f"Few-Shot LLM (k=3, {args.model})",
        client=client,
        template=template,
        test_tickets=test_slice,
        selector=selector,
        few_shot_k=3,
        model=args.model,
    )

    print(f"=== AI03 Lab: LLM Ticket Classifier vs ML Baseline [{mode_label}] ===")
    print(format_comparison_table([ml_row, zero_shot_row, few_shot_row]))


if __name__ == "__main__":
    main()
