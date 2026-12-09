"""Deterministic unit tests for AI05 chunking, BM25, RRF, reranking, and metrics."""

from __future__ import annotations

from ai_lab.ai05_advanced_rag import (
    BM25Retriever,
    chunk_fixed_500,
    chunk_recursive_800_100,
    reciprocal_rank_fusion,
    rerank_candidates,
    run_mini_project_1,
)
from ai_lab.ai05_retrieval_eval import (
    THIRTY_LABELLED_QUERIES,
    evaluate_ranked_lists,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_retrieval_metrics_math() -> None:
    rel = {"docA", "docB"}
    ranked = ["docX", "docA", "docY", "docB", "docZ"]

    assert precision_at_k(ranked, rel, k=5) == 0.4
    assert recall_at_k(ranked, rel, k=5) == 1.0
    assert reciprocal_rank(ranked, rel, k=5) == 0.5

    metrics = evaluate_ranked_lists(
        [(THIRTY_LABELLED_QUERIES[0], ["hr_leave_policy.md::Annual Leave"])],
        k=3,
    )
    assert metrics.hit_rate == 1.0
    assert metrics.mrr == 1.0


def test_chunkers_bm25_rrf_and_reranker() -> None:
    fixed = chunk_fixed_500()
    rec = chunk_recursive_800_100()
    assert len(fixed) >= 4
    assert len(rec) == 12

    bm25 = BM25Retriever(rec)
    hits = bm25.search("15-minute VPN outage SLA", top_k=3)
    assert len(hits) == 3
    assert rec[hits[0][0]].chunk_id == "it_support_sla#1"

    fused = reciprocal_rank_fusion([[0, 1, 2], [2, 0, 3]], top_k=3)
    assert fused[0][0] in {0, 2}

    reranked = rerank_candidates(
        "15-minute VPN outage SLA",
        rec,
        fused,
        vec_scores={i: 0.5 for i in range(len(rec))},
        top_k=2,
    )
    assert len(reranked) == 2


def test_mini_project_1_30_queries_improves_over_v1() -> None:
    summaries = run_mini_project_1(use_mock=True)
    assert len(summaries) == 3
    v1, hybrid, v2 = summaries

    assert v2.metrics_k3.hit_rate >= v1.metrics_k3.hit_rate
    assert v2.metrics_k5.mrr >= v1.metrics_k5.mrr
    assert v2.answer_accuracy >= 0.80
    assert v2.refusal_accuracy >= 0.80
