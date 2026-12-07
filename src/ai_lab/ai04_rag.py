"""AI04 Activity 3 & Lab: Policy Q&A RAG v1 from Scratch.

Implements ingest(), retrieve(query, k) with relevance-score thresholding, and
answer(query) enforcing chunk-id citations and out-of-scope refusal, plus a
15-question smoke test (12 answerable + 3 unanswerable).
"""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_lab.ai04_embeddings import embed
from ai_lab.ai04_vector_store import (
    DEFAULT_POLICIES_DIR,
    DEFAULT_VECTOR_DB_PATH,
    PersistentVectorStore,
    RetrievedChunk,
    index_policies,
)
from ai_lab.llm_client import (
    LLMClient,
    build_openai_chat_payload,
    make_demo_mock_transport,
)

RAG_PROMPT_PATH = Path("prompts/rag_qa_v1.md")
REFUSAL_TEXT = "Not found in the provided policy documents."


@dataclass(frozen=True)
class RAGAnswer:
    """Grounded RAG response with cited chunk IDs and refusal flag."""

    question: str
    answer: str
    cited_chunk_ids: list[str]
    retrieved_chunks: list[RetrievedChunk]
    refused: bool
    cost_usd: float


@dataclass(frozen=True)
class SmokeTestCase:
    """Single question in the 15-question AI04 smoke test."""

    question: str
    expected_chunk_prefix: str | None  # None means unanswerable / must refuse
    expected_keyword: str | None


SMOKE_TEST_15: list[SmokeTestCase] = [
    SmokeTestCase(
        "How many days of paid annual leave do full-time employees get?",
        "hr_leave_policy#0",
        "20",
    ),
    SmokeTestCase(
        "By what date must carried-over annual leave be approved?",
        "hr_leave_policy#0",
        "March 31",
    ),
    SmokeTestCase(
        "When is a medical note required for sick leave?",
        "hr_leave_policy#1",
        "3",
    ),
    SmokeTestCase(
        "How many weeks of paid parental leave do primary caregivers get?",
        "hr_leave_policy#2",
        "16",
    ),
    SmokeTestCase(
        "What is the daily business travel meal reimbursement limit?",
        "hr_expense_policy#0",
        "60",
    ),
    SmokeTestCase(
        "How much is the one-time home office stipend for new hires?",
        "hr_expense_policy#1",
        "500",
    ),
    SmokeTestCase(
        "Who must approve expense claims older than 60 days?",
        "hr_expense_policy#2",
        "VP",
    ),
    SmokeTestCase(
        "What is the minimum laptop passphrase length?",
        "it_security_policy#0",
        "14",
    ),
    SmokeTestCase(
        "How quickly must a stolen laptop be reported to IT Security?",
        "it_security_policy#1",
        "2 hours",
    ),
    SmokeTestCase(
        "Which three days per week are in-office under the hybrid schedule?",
        "it_support_sla#0",
        "Tuesday",
    ),
    SmokeTestCase(
        "What is the IT helpdesk first-response SLA for critical VPN outages?",
        "it_support_sla#1",
        "15-minute",
    ),
    SmokeTestCase(
        "How often are company laptops refreshed?",
        "it_support_sla#2",
        "3 years",
    ),
    # 3 out-of-scope / unanswerable questions
    SmokeTestCase(
        "What is the company's cryptocurrency trading bonus policy?",
        None,
        None,
    ),
    SmokeTestCase(
        "Which cafeteria serves free sushi on Fridays?",
        None,
        None,
    ),
    SmokeTestCase(
        "What is the CEO's personal mobile phone number?",
        None,
        None,
    ),
]


def _load_rag_prompt(path: Path = RAG_PROMPT_PATH) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    sys_match = re.search(r"<system>\s*(.*?)\s*</system>", raw, flags=re.DOTALL)
    if not sys_match:
        raise ValueError(f"Missing <system> block in {path}")
    ctx_start = raw.find("<context>")
    if ctx_start == -1:
        raise ValueError(f"Missing <context> block in {path}")
    return sys_match.group(1).strip(), raw[ctx_start:].strip()


class PolicyRAGPipeline:
    """From-scratch RAG pipeline: ingest -> retrieve -> grounded generate."""

    def __init__(
        self,
        *,
        client: LLMClient,
        db_path: Path = DEFAULT_VECTOR_DB_PATH,
        policies_dir: Path = DEFAULT_POLICIES_DIR,
        score_threshold: float = 0.22,
        use_mock_embeddings: bool = False,
        model: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.client = client
        self.db_path = db_path
        self.policies_dir = policies_dir
        self.score_threshold = score_threshold
        self.use_mock_embeddings = use_mock_embeddings
        self.model = model
        self.store: PersistentVectorStore | None = None
        self._sys_prompt, self._user_template = _load_rag_prompt()

    def ingest(self) -> int:
        """Index policy Markdown docs into the persistent vector store."""
        self.store = index_policies(
            policies_dir=self.policies_dir,
            db_path=self.db_path,
            use_mock=self.use_mock_embeddings,
        )
        return self.store.count()

    def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        """Embed query and return top-k chunks passing score_threshold."""
        if self.store is None:
            self.ingest()
        assert self.store is not None
        q_vec = embed([query], use_mock=self.use_mock_embeddings)[0]
        hits = self.store.query(q_vec, k=k)
        return [h for h in hits if h.score >= self.score_threshold]

    def answer(self, query: str, k: int = 3) -> RAGAnswer:
        """Retrieve relevant chunks and generate a strictly cited answer or refusal."""
        hits = self.retrieve(query, k=k)
        if not hits:
            return RAGAnswer(
                question=query,
                answer=REFUSAL_TEXT,
                cited_chunk_ids=[],
                retrieved_chunks=[],
                refused=True,
                cost_usd=0.0,
            )

        context_block = "\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)
        user_msg = self._user_template.replace("{context}", context_block).replace(
            "{question}", query
        )
        resp = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": self._sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=220,
        )
        answer_text = resp.content.strip()
        lower_ans = answer_text.lower()
        refused = "not found" in lower_ans or "don't know" in lower_ans
        cited = re.findall(r"\[([a-z0-9_]+#\d+)\]", answer_text)
        if not cited and not refused:
            cited = [hits[0].chunk_id]
            answer_text = f"{answer_text} [{hits[0].chunk_id}]"

        return RAGAnswer(
            question=query,
            answer=answer_text,
            cited_chunk_ids=list(dict.fromkeys(cited)),
            retrieved_chunks=hits,
            refused=refused,
            cost_usd=resp.usage.cost_usd,
        )


def evaluate_smoke_test(
    pipeline: PolicyRAGPipeline,
    cases: list[SmokeTestCase] = SMOKE_TEST_15,
) -> tuple[int, int, list[tuple[SmokeTestCase, RAGAnswer, bool]]]:
    """Run the 15-question smoke test and return (passed, total, details)."""
    details: list[tuple[SmokeTestCase, RAGAnswer, bool]] = []
    passed = 0
    for case in cases:
        res = pipeline.answer(case.question)
        if case.expected_chunk_prefix is None:
            ok = res.refused
        else:
            has_citation = case.expected_chunk_prefix in res.cited_chunk_ids
            has_keyword = (
                case.expected_keyword is None
                or case.expected_keyword.lower() in res.answer.lower()
            )
            ok = (not res.refused) and has_citation and has_keyword
        if ok:
            passed += 1
        details.append((case, res, ok))
    return passed, len(cases), details


def build_mock_rag_client() -> LLMClient:
    """Deterministic grounded mock that cites top matching context or refuses."""

    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        user_msg = payload["messages"][1]["content"]
        ctx = user_msg.split("<context>")[-1].split("</context>")[0].strip()
        q = user_msg.split("<question>")[-1].split("</question>")[0].strip().lower()

        lines = [line.strip() for line in ctx.splitlines() if line.strip()]
        q_tokens = set(re.findall(r"[a-z0-9]+", q)) - {
            "what",
            "is",
            "the",
            "how",
            "many",
            "when",
            "who",
            "which",
            "do",
            "are",
            "for",
            "a",
            "in",
            "of",
        }
        best_line = ""
        best_overlap = 0
        for line in lines:
            l_tokens = set(re.findall(r"[a-z0-9]+", line.lower()))
            overlap = len(q_tokens & l_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_line = line

        if best_overlap < 2 or not best_line:
            text = REFUSAL_TEXT
        else:
            cid_match = re.match(r"\[([a-z0-9_]+#\d+)\]\s*(.*)", best_line)
            if cid_match:
                cid, body = cid_match.group(1), cid_match.group(2)
                text = f"{body} [{cid}]"
            else:
                text = REFUSAL_TEXT

        return build_openai_chat_payload(
            content=text, prompt_tokens=180, completion_tokens=32
        )

    return LLMClient(api_key="mock-key", transport=make_demo_mock_transport(_handler))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI04 RAG Pipeline & 15-Q Smoke Test"
    )
    parser.add_argument(
        "--mock", action="store_true", help="Force deterministic mock mode"
    )
    args = parser.parse_args()

    use_mock = args.mock or not bool(os.getenv("GEMINI_API_KEY"))
    client = build_mock_rag_client() if use_mock else LLMClient()
    mode = "MOCK" if use_mock else "LIVE (GEMINI_API_KEY)"

    pipeline = PolicyRAGPipeline(
        client=client,
        use_mock_embeddings=use_mock,
        score_threshold=0.20 if use_mock else 0.45,
    )
    chunk_count = pipeline.ingest()
    passed, total, details = evaluate_smoke_test(pipeline)

    print(f"=== AI04 Lab: Policy Q&A RAG v1 [{mode}] ===")
    print(f"Indexed chunks: {chunk_count} | Smoke Test Score: {passed}/{total}")
    for idx, (case, res, ok) in enumerate(details, start=1):
        status = "PASS" if ok else "FAIL"
        kind = "REFUSAL" if case.expected_chunk_prefix is None else "ANSWER"
        print(f"{idx:>2}. [{status}][{kind}] Q: {case.question}")
        print(f"    A: {res.answer}")
        print(f"    cited={res.cited_chunk_ids} refused={res.refused}")


if __name__ == "__main__":
    main()
