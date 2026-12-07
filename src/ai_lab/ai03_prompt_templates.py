"""AI03 Activity 3: Prompt & Context Engineering in Code.

Loads versioned prompt templates from prompts/ (v1, v2), dynamically selects
the top-k most similar few-shot examples from the training split only using
TF-IDF cosine similarity, and compares v1 vs v2 on 5 test inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from ai_lab.ai03_structured_tools import Priority, TicketSample, load_ticket_samples
from ai_lab.llm_client import (
    LLMClient,
    build_openai_chat_payload,
    make_demo_mock_transport,
    strip_json_fences,
)
from ai_lab.ticket_classifier import DEFAULT_DATASET_PATH

PROMPTS_DIR = Path("prompts")


class PromptPrediction(BaseModel):
    """Structured classification output from a versioned prompt template."""

    priority: Priority
    reason: str


@dataclass(frozen=True)
class LoadedPromptTemplate:
    """Parsed versioned prompt template with system and user sections."""

    version: str
    path: Path
    system_prompt: str
    user_template: str


def load_prompt_template(
    version: str = "v2",
    prompts_dir: Path = PROMPTS_DIR,
) -> LoadedPromptTemplate:
    """Load a versioned template file (e.g. prompts/ticket_classifier_v2.md)."""
    path = prompts_dir / f"ticket_classifier_{version}.md"
    raw = path.read_text(encoding="utf-8")

    sys_match = re.search(r"<system>\s*(.*?)\s*</system>", raw, flags=re.DOTALL)
    if not sys_match:
        raise ValueError(f"Missing <system> block in {path}")
    system_prompt = sys_match.group(1).strip()

    # Keep <context>, <examples>, and <ticket> in the user prompt
    ctx_start = raw.find("<context>")
    if ctx_start == -1:
        raise ValueError(f"Missing <context> block in {path}")
    user_template = raw[ctx_start:].strip()

    return LoadedPromptTemplate(
        version=version,
        path=path,
        system_prompt=system_prompt,
        user_template=user_template,
    )


class DynamicFewShotSelector:
    """Selects top-k similar training tickets without touching the test split."""

    def __init__(self, train_samples: list[TicketSample]) -> None:
        self._train_samples = train_samples
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        train_texts = [s.text for s in train_samples]
        self._train_matrix = self._vectorizer.fit_transform(train_texts)

    def select(self, query_ticket: TicketSample, k: int = 4) -> list[TicketSample]:
        """Return the k most similar training tickets for a query ticket."""
        if k <= 0 or not self._train_samples:
            return []
        query_vec = self._vectorizer.transform([query_ticket.text])
        sims = cosine_similarity(query_vec, self._train_matrix).ravel()
        top_indices = sims.argsort()[::-1][:k]
        return [self._train_samples[int(i)] for i in top_indices]


def format_examples_xml(examples: list[TicketSample]) -> str:
    """Format selected few-shot examples cleanly inside XML tags."""
    if not examples:
        return "No examples provided (zero-shot mode)."
    lines: list[str] = []
    for idx, ex in enumerate(examples, start=1):
        lines.append(
            f'<example index="{idx}">\n'
            f"  Title: {ex.title}\n"
            f"  Description: {ex.description}\n"
            f"  Channel: {ex.channel}\n"
            f"  Priority: {ex.priority}\n"
            "</example>"
        )
    return "\n".join(lines)


def render_classification_messages(
    template: LoadedPromptTemplate,
    ticket: TicketSample,
    examples: list[TicketSample],
) -> list[dict[str, Any]]:
    """Render system + user messages from a versioned prompt template."""
    user_content = (
        template.user_template.replace("{examples}", format_examples_xml(examples))
        .replace("{title}", ticket.title)
        .replace("{description}", ticket.description)
        .replace("{channel}", ticket.channel)
    )
    return [
        {"role": "system", "content": template.system_prompt},
        {"role": "user", "content": user_content},
    ]


def classify_with_template(
    client: LLMClient,
    template: LoadedPromptTemplate,
    ticket: TicketSample,
    examples: list[TicketSample],
    model: str = "gemini-3.5-flash-lite",
) -> tuple[PromptPrediction, float, float]:
    """Run one ticket through a template -> (prediction, latency_ms, cost)."""
    messages = render_classification_messages(template, ticket, examples)
    resp = client.chat(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=140,
        response_format={"type": "json_object"},
    )
    pred = PromptPrediction.model_validate_json(strip_json_fences(resp.content))
    return pred, resp.latency_ms, resp.usage.cost_usd


def _build_mock_client() -> LLMClient:
    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        sys_msg = payload["messages"][0]["content"]
        user_msg = payload["messages"][1]["content"]
        ticket_block = user_msg.split("<ticket>")[-1].lower()

        is_v2 = "do not let polite or urgent tone alone" in sys_msg.lower()
        if (
            "gst" in ticket_block
            or "warehouse" in ticket_block
            or "outage" in ticket_block
        ):
            priority: Priority = "Critical"
        elif "cannot log in" in ticket_block or "delivery date" in ticket_block:
            priority = "High"
        elif "footer" in ticket_block or "dark mode" in ticket_block:
            priority = "Low" if is_v2 or "urgent" not in ticket_block else "Medium"
        else:
            priority = "Medium"

        return build_openai_chat_payload(
            content=json.dumps(
                {
                    "priority": priority,
                    "reason": f"Classified using {'v2' if is_v2 else 'v1'} rules.",
                }
            ),
            prompt_tokens=160,
            completion_tokens=24,
        )

    return LLMClient(api_key="mock-key", transport=make_demo_mock_transport(_handler))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI03 Activity 3: Versioned Prompt Templates"
    )
    parser.add_argument(
        "--mock", action="store_true", help="Force deterministic mock mode"
    )
    args = parser.parse_args()

    use_mock = args.mock or not bool(os.getenv("GEMINI_API_KEY"))
    client = _build_mock_client() if use_mock else LLMClient()
    mode_label = "MOCK" if use_mock else "LIVE (GEMINI_API_KEY)"

    samples = load_ticket_samples(DEFAULT_DATASET_PATH)
    train_samples, test_samples = train_test_split(
        samples,
        test_size=0.25,
        random_state=42,
        stratify=[s.priority for s in samples],
    )
    selector = DynamicFewShotSelector(train_samples)
    v1 = load_prompt_template("v1")
    v2 = load_prompt_template("v2")

    print(f"=== AI03 Activity 3: Prompt Templates v1 vs v2 [{mode_label}] ===")
    for ticket in test_samples[:5]:
        dyn_examples = selector.select(ticket, k=3)
        p1, _, _ = classify_with_template(client, v1, ticket, dyn_examples)
        p2, _, _ = classify_with_template(client, v2, ticket, dyn_examples)
        ex_ids = [ex.ticket_id for ex in dyn_examples]
        print(
            f"- {ticket.ticket_id} (true={ticket.priority:<8}) | "
            f"v1={p1.priority:<8} v2={p2.priority:<8} | dynamic_examples={ex_ids}"
        )


if __name__ == "__main__":
    main()
