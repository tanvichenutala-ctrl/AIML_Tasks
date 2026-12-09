"""AI07 Activities 2 & 3: Agent Memory (Compaction + LTM) & Multi-Agent Supervisor.

Covers:
1. Short-term memory (sliding window + token-budget compaction retaining key facts).
2. Long-term persistent SQLite fact memory recalled by cosine similarity.
3. Multi-agent Supervisor routing 3 prompts to 'researcher' or 'math' workers.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ai_lab.ai04_embeddings import cosine_similarity, embed
from ai_lab.ai05_advanced_rag import BM25Retriever, chunk_recursive_800_100

DEFAULT_LTM_DB_PATH = Path("artifacts/agent_long_term_memory.db")


@dataclass(frozen=True)
class Turn:
    """Single conversation message."""

    role: Literal["user", "assistant"]
    content: str


@dataclass
class ConversationMemory:
    """Short-term memory with automatic compaction to stay under token_budget."""

    max_recent_turns: int = 4
    token_budget: int = 120
    summary_facts: list[str] = field(default_factory=list)
    recent_turns: list[Turn] = field(default_factory=list)

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text.split()))

    def total_tokens(self) -> int:
        summary_text = " ".join(self.summary_facts)
        turns_text = " ".join(t.content for t in self.recent_turns)
        return self.estimate_tokens(summary_text) + self.estimate_tokens(turns_text)

    def add_turn(self, role: Literal["user", "assistant"], content: str) -> None:
        self.recent_turns.append(Turn(role=role, content=content))
        while (
            len(self.recent_turns) > self.max_recent_turns
            or self.total_tokens() > self.token_budget
        ):
            if len(self.recent_turns) <= 2:
                break
            oldest = self.recent_turns.pop(0)
            # Extract key fact (preserve numbers, ticket IDs, names, or short clause)
            snippet = oldest.content.strip().split(".")[0][:80]
            fact = f"[{oldest.role}] {snippet}"
            if fact not in self.summary_facts:
                self.summary_facts.append(fact)
            if len(self.summary_facts) > 6:
                self.summary_facts.pop(0)


class LongTermMemoryStore:
    """Persistent SQLite long-term fact store recalled by embedding similarity."""

    def __init__(
        self,
        db_path: Path = DEFAULT_LTM_DB_PATH,
        *,
        use_mock_embeddings: bool = True,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.use_mock_embeddings = use_mock_embeddings
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact_text TEXT UNIQUE NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_fact(self, fact_text: str) -> None:
        vec = embed([fact_text], use_mock=self.use_mock_embeddings)[0]
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO facts (fact_text, embedding_json) "
                "VALUES (?, ?)",
                (fact_text, json.dumps(vec)),
            )
            conn.commit()

    def recall(self, query: str, *, top_k: int = 2) -> list[tuple[str, float]]:
        q_vec = embed([query], use_mock=self.use_mock_embeddings)[0]
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT fact_text, embedding_json FROM facts"
            ).fetchall()
        scored = [
            (text, round(cosine_similarity(q_vec, json.loads(emb)), 4))
            for text, emb in rows
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


@dataclass(frozen=True)
class SupervisorRouteLog:
    """Logs which specialist worker handled a prompt."""

    prompt: str
    worker: Literal["researcher", "math"]
    output: str


class SupervisorOrchestrator:
    """Routes prompts between a 'researcher' worker and a 'math' worker."""

    def __init__(self) -> None:
        self._chunks = chunk_recursive_800_100()
        self._bm25 = BM25Retriever(self._chunks)

    def _run_researcher(self, query: str) -> str:
        idx, _ = self._bm25.search(query, top_k=1)[0]
        return f"[{self._chunks[idx].chunk_id}] {self._chunks[idx].text}"

    @staticmethod
    def _run_math(query: str) -> str:
        # Safe numeric expression evaluation (digits and + - * / . ( ) only)
        expr_match = re.search(r"[\d\s\+\-\*\/\(\)\.]+", query)
        if not expr_match:
            return "No arithmetic expression found."
        expr = expr_match.group(0).strip()
        if not re.fullmatch(r"[\d\s\+\-\*\/\(\)\.]+", expr):
            return "Unsupported expression."
        result = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
        return f"{expr} = {result}"

    def handle(self, prompt: str) -> SupervisorRouteLog:
        has_math = bool(re.search(r"\d+\s*[\+\-\*\/]\s*\d+", prompt))
        worker: Literal["researcher", "math"] = "math" if has_math else "researcher"
        out = (
            self._run_math(prompt) if worker == "math" else self._run_researcher(prompt)
        )
        return SupervisorRouteLog(prompt=prompt, worker=worker, output=out)


def main() -> None:
    print("=== AI07 Activity 2: Short-Term Compaction & Long-Term Memory ===")
    mem = ConversationMemory(max_recent_turns=4, token_budget=70)
    turns = [
        ("user", "Hi, my employee ID is EMP-402 and my laptop is macOS."),
        ("assistant", "Got it, noted EMP-402 on macOS."),
        ("user", "My VPN keeps dropping on home Wi-Fi."),
        ("assistant", "Try disabling Wi-Fi power saving mode."),
        ("user", "Also, I need to expense a $45 dinner receipt."),
        ("assistant", "Meal expenses up to $60/day are covered within 30 days."),
    ]
    for role, text in turns:
        mem.add_turn(role, text)  # type: ignore[arg-type]

    print(
        f"Recent turns: {len(mem.recent_turns)} | "
        f"Estimated tokens: {mem.total_tokens()} (budget={mem.token_budget})"
    )
    print(f"Compacted summary facts: {mem.summary_facts}")

    ltm = LongTermMemoryStore()
    ltm.save_fact("Employee EMP-402 uses a macOS laptop and lives in Austin.")
    ltm.save_fact("Primary caregivers receive 16 weeks paid parental leave.")
    ltm.save_fact("Travel meals are reimbursed up to $60 USD per day.")
    print(
        "Long-term recall('which OS does EMP-402 use?'):",
        ltm.recall("macOS EMP-402", top_k=1),
    )

    print("\n=== AI07 Activity 3: Supervisor Multi-Agent Routing ===")
    sup = SupervisorOrchestrator()
    prompts = [
        "Calculate 60 * 5 + 500 for 5 travel meal days plus stipend.",
        "What is the home office stipend amount in our policy?",
        "Compute (14 + 6) * 3 for annual leave hours.",
    ]
    for p in prompts:
        log = sup.handle(p)
        print(f"  [{log.worker}] Q: {log.prompt}")
        print(f"      -> {log.output[:110]}")


if __name__ == "__main__":
    main()
