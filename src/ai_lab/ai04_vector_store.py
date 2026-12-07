"""AI04 Activity 2: Persistent Vector Store (SQLite + NumPy) with Metadata Filters.

Chunks synthetic Markdown policy documents by section, stores embeddings and
metadata (source, section) in SQLite, and executes filtered similarity queries.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ai_lab.ai04_embeddings import cosine_similarity, embed

DEFAULT_POLICIES_DIR = Path("data/policies")
DEFAULT_VECTOR_DB_PATH = Path("artifacts/policy_vectors.db")


@dataclass(frozen=True)
class DocumentChunk:
    """Single policy chunk with source & section metadata."""

    chunk_id: str
    text: str
    source: str
    section: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk returned from vector similarity search."""

    chunk_id: str
    text: str
    source: str
    section: str
    score: float


def chunk_markdown_file(path: Path) -> list[DocumentChunk]:
    """Split a Markdown file by '##' headings into metadata-tagged chunks."""
    content = path.read_text(encoding="utf-8")
    source = path.name
    stem = path.stem

    chunks: list[DocumentChunk] = []
    current_section = "Overview"
    buffer: list[str] = []

    def _flush() -> None:
        body = " ".join(line.strip() for line in buffer if line.strip()).strip()
        if body:
            chunk_id = f"{stem}#{len(chunks)}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=f"[{source} - {current_section}] {body}",
                    source=source,
                    section=current_section,
                )
            )

    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            continue
        if stripped.startswith("## "):
            _flush()
            buffer = []
            current_section = stripped.removeprefix("## ").strip()
            continue
        buffer.append(stripped)
    _flush()
    return chunks


def load_policy_chunks(
    policies_dir: Path = DEFAULT_POLICIES_DIR,
) -> list[DocumentChunk]:
    """Load and chunk all Markdown files in policies_dir."""
    all_chunks: list[DocumentChunk] = []
    for md_path in sorted(policies_dir.glob("*.md")):
        all_chunks.extend(chunk_markdown_file(md_path))
    return all_chunks


class PersistentVectorStore:
    """SQLite-backed persistent vector collection with metadata filtering."""

    def __init__(self, db_path: Path = DEFAULT_VECTOR_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    section TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_chunks(
        self, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> int:
        """Insert or update chunks with their embedding vectors."""
        with self._connect() as conn:
            for chunk, vec in zip(chunks, embeddings, strict=True):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks
                        (chunk_id, text, source, section, embedding_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.text,
                        chunk.source,
                        chunk.section,
                        json.dumps(vec),
                    ),
                )
            conn.commit()
        return len(chunks)

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0

    def query(
        self,
        query_embedding: list[float],
        *,
        k: int = 3,
        source_filter: str | None = None,
        section_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks matching optional source/section metadata filters."""
        sql = "SELECT chunk_id, text, source, section, embedding_json FROM chunks"
        clauses: list[str] = []
        params: list[str] = []
        if source_filter is not None:
            clauses.append("source = ?")
            params.append(source_filter)
        if section_filter is not None:
            clauses.append("section = ?")
            params.append(section_filter)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        scored: list[RetrievedChunk] = []
        for chunk_id, text, source, section, emb_json in rows:
            vec = json.loads(emb_json)
            score = cosine_similarity(query_embedding, vec)
            scored.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    source=source,
                    section=section,
                    score=round(score, 4),
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]


def index_policies(
    *,
    policies_dir: Path = DEFAULT_POLICIES_DIR,
    db_path: Path = DEFAULT_VECTOR_DB_PATH,
    use_mock: bool = False,
) -> PersistentVectorStore:
    """Ingest, chunk, embed, and persist all policy Markdown documents."""
    chunks = load_policy_chunks(policies_dir)
    embeddings = embed([c.text for c in chunks], use_mock=use_mock)
    store = PersistentVectorStore(db_path=db_path)
    store.upsert_chunks(chunks, embeddings)
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description="AI04 Activity 2: Vector Store")
    parser.add_argument("--mock", action="store_true", help="Force local embeddings")
    args = parser.parse_args()

    use_mock = args.mock or not bool(os.getenv("GEMINI_API_KEY"))
    store = index_policies(use_mock=use_mock)
    print(f"=== AI04 Activity 2: Persistent Vector Store ({store.count()} chunks) ===")

    filtered_queries = [
        ("How much is the home office stipend?", "hr_expense_policy.md", None),
        ("What is the laptop password length?", "it_security_policy.md", None),
        ("How many paid leave days carry over?", None, "Annual Leave"),
    ]
    for query_text, src, sec in filtered_queries:
        q_vec = embed([query_text], use_mock=use_mock)[0]
        hits = store.query(q_vec, k=2, source_filter=src, section_filter=sec)
        print(f"\nQuery: '{query_text}' | filter(source={src}, section={sec})")
        for hit in hits:
            print(f"  - [{hit.chunk_id}] score={hit.score:.4f} | {hit.text}")


if __name__ == "__main__":
    main()
