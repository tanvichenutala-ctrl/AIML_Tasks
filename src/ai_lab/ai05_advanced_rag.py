"""AI05: Advanced RAG (Chunking, BM25 Hybrid, RRF, Reranking) & Mini-Project 1.

Covers all Day 13 activities and Mini-Project 1 evaluation criteria:
1. Chunking comparison: fixed 500-char vs recursive 800/100 overlap on 5 queries.
2. BM25 (Okapi) + Vector retrieval fused with Reciprocal Rank Fusion (RRF).
3. Top-10 cross-feature reranker comparing Hit-Rate@k, MRR, Precision@5, Recall@5.
4. Mini-Project 1 (30 labelled queries: 25 answerable + 5 out-of-scope) comparing
   Baseline v1 -> Hybrid RRF -> RAG v2 (Hybrid + Rerank) with cost & latency.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai_lab.ai04_embeddings import cosine_similarity, embed
from ai_lab.ai04_rag import REFUSAL_TEXT, build_mock_rag_client
from ai_lab.ai04_vector_store import DEFAULT_POLICIES_DIR, load_policy_chunks
from ai_lab.ai05_retrieval_eval import (
    THIRTY_LABELLED_QUERIES,
    LabelledQuery,
    RetrievalMetrics,
    evaluate_ranked_lists,
)
from ai_lab.llm_client import LLMClient


@dataclass(frozen=True)
class IndexedChunk:
    """Chunk with source/section tag(s) for retrieval evaluation."""

    chunk_id: str
    text: str
    source: str
    tags: tuple[str, ...]  # e.g. ("hr_leave_policy.md::Annual Leave",)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_fixed_500(policies_dir: Path = DEFAULT_POLICIES_DIR) -> list[IndexedChunk]:
    """Fixed 500-character chunker (no overlap) across each policy file."""
    chunks: list[IndexedChunk] = []
    for md_path in sorted(policies_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        source = md_path.name
        # Track section offsets so each 500-char slice keeps accurate ground-truth tags
        section_spans: list[tuple[int, int, str]] = []
        current_sec = "Overview"
        sec_start = 0
        pos = 0
        for line in raw.splitlines(keepends=True):
            if line.strip().startswith("## "):
                if pos > sec_start:
                    section_spans.append((sec_start, pos, current_sec))
                current_sec = line.strip().removeprefix("## ").strip()
                sec_start = pos
            pos += len(line)
        if pos > sec_start:
            section_spans.append((sec_start, pos, current_sec))

        step = 500
        for idx, start in enumerate(range(0, len(raw), step)):
            end = min(start + step, len(raw))
            slice_text = " ".join(raw[start:end].split())
            if not slice_text:
                continue
            tags = tuple(
                f"{source}::{sec}"
                for s_a, s_b, sec in section_spans
                if s_a < end and s_b > start
            )
            chunks.append(
                IndexedChunk(
                    chunk_id=f"{md_path.stem}_f500#{idx}",
                    text=slice_text,
                    source=source,
                    tags=tags or (f"{source}::Overview",),
                )
            )
    return chunks


def chunk_recursive_800_100(
    policies_dir: Path = DEFAULT_POLICIES_DIR,
    *,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[IndexedChunk]:
    """Recursive section/paragraph chunker (max 800 chars, 100-char overlap)."""
    base_chunks = load_policy_chunks(policies_dir)
    out: list[IndexedChunk] = []
    for c in base_chunks:
        text = c.text
        tag = (f"{c.source}::{c.section}",)
        if len(text) <= chunk_size:
            out.append(
                IndexedChunk(chunk_id=c.chunk_id, text=text, source=c.source, tags=tag)
            )
            continue
        step = max(chunk_size - overlap, 100)
        for sub_idx, start in enumerate(range(0, len(text), step)):
            piece = text[start : start + chunk_size].strip()
            if piece:
                out.append(
                    IndexedChunk(
                        chunk_id=f"{c.chunk_id}_r{sub_idx}",
                        text=piece,
                        source=c.source,
                        tags=tag,
                    )
                )
    return out


class BM25Retriever:
    """Pure-Python Okapi BM25 retriever (k1=1.5, b=0.75)."""

    def __init__(
        self, chunks: list[IndexedChunk], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_tokens = [_tokenize(c.text) for c in chunks]
        self._doc_freqs = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens = [len(toks) for toks in self._doc_tokens]
        self._avgdl = sum(self._doc_lens) / len(chunks) if chunks else 1.0

        df: Counter[str] = Counter()
        for freqs in self._doc_freqs:
            for term in freqs:
                df[term] += 1
        n = len(chunks)
        self._idf = {
            term: math.log((n - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def search(self, query: str, *, top_k: int = 10) -> list[tuple[int, float]]:
        """Return list of (chunk_index, bm25_score) sorted descending."""
        q_tokens = _tokenize(query)
        scores: list[tuple[int, float]] = []
        for idx, freqs in enumerate(self._doc_freqs):
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                if term not in freqs:
                    continue
                tf = freqs[term]
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores.append((idx, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    *,
    rrf_k: int = 60,
    top_k: int = 10,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked index lists using Reciprocal Rank Fusion (RRF)."""
    fused: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, doc_idx in enumerate(ranking, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))
    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return ordered[:top_k]


def rerank_candidates(
    query: str,
    chunks: list[IndexedChunk],
    candidate_indices: list[tuple[int, float]],
    vec_scores: dict[int, float],
    *,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """Cross-feature reranker combining lexical coverage, bigrams, and vector score."""
    q_tokens = [
        t for t in _tokenize(query) if t not in {"what", "is", "the", "how", "for", "a"}
    ]
    q_set = set(q_tokens)
    q_bigrams = set(zip(q_tokens, q_tokens[1:], strict=False))

    reranked: list[tuple[int, float]] = []
    for doc_idx, rrf_score in candidate_indices:
        d_tokens = _tokenize(chunks[doc_idx].text)
        d_set = set(d_tokens)
        d_bigrams = set(zip(d_tokens, d_tokens[1:], strict=False))

        token_cov = len(q_set & d_set) / len(q_set) if q_set else 0.0
        bigram_cov = len(q_bigrams & d_bigrams) / len(q_bigrams) if q_bigrams else 0.0
        v_score = vec_scores.get(doc_idx, 0.0)

        combined = (
            0.45 * token_cov + 0.20 * bigram_cov + 0.25 * v_score + 2.0 * rrf_score
        )
        reranked.append((doc_idx, round(combined, 4)))

    reranked.sort(key=lambda item: item[1], reverse=True)
    return reranked[:top_k]


@dataclass(frozen=True)
class PipelineEvalSummary:
    """Combined retrieval + QA + cost/latency summary for Mini-Project 1."""

    name: str
    metrics_k3: RetrievalMetrics
    metrics_k5: RetrievalMetrics
    answer_accuracy: float
    refusal_accuracy: float
    p95_retrieval_ms: float
    cost_per_1k_usd: float


def _evaluate_variant(
    *,
    name: str,
    chunks: list[IndexedChunk],
    queries: list[LabelledQuery],
    client: LLMClient,
    mode: str,  # "vector" | "hybrid_rrf" | "hybrid_rerank"
    use_mock_embeddings: bool,
) -> PipelineEvalSummary:
    chunk_vecs = embed([c.text for c in chunks], use_mock=use_mock_embeddings)
    bm25 = BM25Retriever(chunks)

    ranked_for_eval: list[tuple[LabelledQuery, list[str]]] = []
    latencies_ms: list[float] = []
    answerable_ok = 0
    answerable_total = 0
    refusal_ok = 0
    refusal_total = 0
    total_llm_cost = 0.0

    for q in queries:
        t0 = time.perf_counter()
        q_vec = embed([q.question], use_mock=use_mock_embeddings)[0]
        vec_scored = sorted(
            ((i, cosine_similarity(q_vec, v)) for i, v in enumerate(chunk_vecs)),
            key=lambda x: x[1],
            reverse=True,
        )
        vec_score_map = dict(vec_scored)

        if mode == "vector":
            chosen = vec_scored[:5]
        else:
            bm25_top = [i for i, _ in bm25.search(q.question, top_k=10)]
            vec_top = [i for i, _ in vec_scored[:10]]
            fused = reciprocal_rank_fusion([vec_top, bm25_top], top_k=10)
            if mode == "hybrid_rrf":
                chosen = fused[:5]
            else:
                chosen = rerank_candidates(
                    q.question, chunks, fused, vec_score_map, top_k=5
                )

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Preserve order of unique tags across top-5 chunks for RetrievalMetrics
        ordered_tags: list[str] = []
        for idx, _ in chosen:
            for tag in chunks[idx].tags:
                if tag not in ordered_tags:
                    ordered_tags.append(tag)
        ranked_for_eval.append((q, ordered_tags))

        # Grounded QA check on top-3 retrieved chunks
        top_vec = max(vec_score_map.get(idx, 0.0) for idx, _ in chosen[:3])
        threshold = 0.20 if use_mock_embeddings else 0.45
        if top_vec < threshold:
            ans_text = REFUSAL_TEXT
            refused = True
        else:
            ctx = "\n".join(
                f"[{chunks[idx].chunk_id}] {chunks[idx].text}" for idx, _ in chosen[:3]
            )
            resp = client.chat(
                model="gemini-3.5-flash-lite",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer ONLY from <context> and cite [chunk_id], "
                            f"or reply '{REFUSAL_TEXT}'."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"<context>\n{ctx}\n</context>\n"
                            f"<question>\n{q.question}\n</question>"
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=160,
            )
            total_llm_cost += resp.usage.cost_usd
            ans_text = resp.content.strip()
            refused = "not found" in ans_text.lower()

        if q.expected_keyword is None:
            refusal_total += 1
            if refused:
                refusal_ok += 1
        else:
            answerable_total += 1
            if (not refused) and (q.expected_keyword.lower() in ans_text.lower()):
                answerable_ok += 1

    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    cost_1k = (total_llm_cost / len(queries)) * 1000.0 if queries else 0.0

    return PipelineEvalSummary(
        name=name,
        metrics_k3=evaluate_ranked_lists(ranked_for_eval, k=3),
        metrics_k5=evaluate_ranked_lists(ranked_for_eval, k=5),
        answer_accuracy=round(answerable_ok / answerable_total, 4),
        refusal_accuracy=round(refusal_ok / refusal_total, 4),
        p95_retrieval_ms=round(p95_ms, 2),
        cost_per_1k_usd=round(cost_1k, 4),
    )


def run_chunker_comparison(use_mock_embeddings: bool = True) -> None:
    """Activity 1A: Compare fixed 500 chars vs recursive 800/100 on 5 queries."""
    fixed_chunks = chunk_fixed_500()
    rec_chunks = chunk_recursive_800_100()
    fixed_vecs = embed([c.text for c in fixed_chunks], use_mock=use_mock_embeddings)
    rec_vecs = embed([c.text for c in rec_chunks], use_mock=use_mock_embeddings)

    print(
        f"=== AI05 Activity 1A: Chunking Comparison "
        f"(fixed_500={len(fixed_chunks)} vs recursive_800_100={len(rec_chunks)}) ==="
    )
    for q in THIRTY_LABELLED_QUERIES[:5]:
        q_vec = embed([q.question], use_mock=use_mock_embeddings)[0]
        f_top = sorted(
            (
                (fixed_chunks[i].chunk_id, cosine_similarity(q_vec, v))
                for i, v in enumerate(fixed_vecs)
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        r_top = sorted(
            (
                (rec_chunks[i].chunk_id, cosine_similarity(q_vec, v))
                for i, v in enumerate(rec_vecs)
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        print(f"- {q.query_id}: {q.question}")
        print(f"    fixed_500 top-3        : {[(c, round(s, 3)) for c, s in f_top]}")
        print(f"    recursive_800_100 top-3: {[(c, round(s, 3)) for c, s in r_top]}")


def run_mini_project_1(
    *, use_mock: bool = False
) -> list[PipelineEvalSummary]:
    """Run all 3 variants over the 30-query labelled benchmark."""
    active_mock = use_mock or not bool(os.getenv("GEMINI_API_KEY"))
    client = build_mock_rag_client() if active_mock else LLMClient()

    fixed_chunks = chunk_fixed_500()
    rec_chunks = chunk_recursive_800_100()

    return [
        _evaluate_variant(
            name="RAG v1 (Fixed-500 + Vector)",
            chunks=fixed_chunks,
            queries=THIRTY_LABELLED_QUERIES,
            client=client,
            mode="vector",
            use_mock_embeddings=active_mock,
        ),
        _evaluate_variant(
            name="Hybrid RRF (Recursive + BM25+Vec)",
            chunks=rec_chunks,
            queries=THIRTY_LABELLED_QUERIES,
            client=client,
            mode="hybrid_rrf",
            use_mock_embeddings=active_mock,
        ),
        _evaluate_variant(
            name="RAG v2 (Hybrid RRF + Reranker)",
            chunks=rec_chunks,
            queries=THIRTY_LABELLED_QUERIES,
            client=client,
            mode="hybrid_rerank",
            use_mock_embeddings=active_mock,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="AI05 Advanced RAG & Mini-Project 1")
    parser.add_argument(
        "--mock", action="store_true", help="Force deterministic offline mode"
    )
    args = parser.parse_args()

    active_mock = args.mock or not bool(os.getenv("GEMINI_API_KEY"))
    run_chunker_comparison(use_mock_embeddings=active_mock)

    print("\n=== AI05 Mini-Project 1: 30-Query Evaluation (v1 -> Hybrid -> v2) ===")
    summaries = run_mini_project_1(use_mock=active_mock)
    print(
        "| Variant | Hit@3 | Hit@5 | MRR@5 | Prec@5 | Rec@5 "
        "| Ans Acc | Refusal | p95 (ms) | $/1k |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for s in summaries:
        print(
            f"| {s.name} | {s.metrics_k3.hit_rate:.4f} | "
            f"{s.metrics_k5.hit_rate:.4f} | {s.metrics_k5.mrr:.4f} | "
            f"{s.metrics_k5.precision_at_k:.4f} | {s.metrics_k5.recall_at_k:.4f} | "
            f"{s.answer_accuracy:.4f} | {s.refusal_accuracy:.4f} | "
            f"{s.p95_retrieval_ms:.2f} | ${s.cost_per_1k_usd:.4f} |"
        )


if __name__ == "__main__":
    main()
