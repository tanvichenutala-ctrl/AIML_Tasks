"""Deterministic unit tests for AI04 embeddings, vector store, and RAG."""

from __future__ import annotations

from pathlib import Path

from ai_lab.ai04_embeddings import (
    TWENTY_TEST_SENTENCES,
    cosine_similarity,
    embed,
    find_nearest_neighbours,
)
from ai_lab.ai04_rag import (
    PolicyRAGPipeline,
    build_mock_rag_client,
    evaluate_smoke_test,
)
from ai_lab.ai04_vector_store import PersistentVectorStore, index_policies


def test_embeddings_batch_cache_and_refund_similarity(tmp_path: Path) -> None:
    cache_file = tmp_path / "emb_cache.json"
    vecs = embed(TWENTY_TEST_SENTENCES, use_mock=True, cache_path=cache_file)
    assert len(vecs) == 20
    assert len(vecs[0]) == 128
    assert cache_file.exists()

    # Cache hit returns identical vectors
    vecs_cached = embed(TWENTY_TEST_SENTENCES, use_mock=True, cache_path=cache_file)
    assert vecs_cached == vecs

    pair_vecs = embed(
        ["refund", "reimbursement", "vacation"], use_mock=True, cache_path=cache_file
    )
    assert cosine_similarity(pair_vecs[0], pair_vecs[1]) > cosine_similarity(
        pair_vecs[0], pair_vecs[2]
    )

    nbrs = find_nearest_neighbours(TWENTY_TEST_SENTENCES, vecs, 0, top_k=2)
    assert len(nbrs) == 2
    assert nbrs[0][1] >= nbrs[1][1]


def test_persistent_vector_store_and_metadata_filters(tmp_path: Path) -> None:
    db_path = tmp_path / "vectors.db"
    store = index_policies(db_path=db_path, use_mock=True)
    assert store.count() == 12

    # Reopen persisted DB from disk
    reopened = PersistentVectorStore(db_path=db_path)
    assert reopened.count() == 12

    q_vec = embed(["home office stipend"], use_mock=True, cache_path=None)[0]
    hits = reopened.query(q_vec, k=3, source_filter="hr_expense_policy.md")
    assert len(hits) == 3
    assert all(h.source == "hr_expense_policy.md" for h in hits)
    assert hits[0].section == "Home Office Stipend"


def test_rag_pipeline_citations_refusal_and_15_question_smoke_test(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "rag.db"
    pipeline = PolicyRAGPipeline(
        client=build_mock_rag_client(),
        db_path=db_path,
        score_threshold=0.20,
        use_mock_embeddings=True,
    )
    assert pipeline.ingest() == 12

    # Off-topic query refuses cleanly
    off_topic = pipeline.answer("What is the CEO's personal phone number?")
    assert off_topic.refused is True
    assert off_topic.cited_chunk_ids == []

    # 15-question smoke test passes >= 11/15 (in fact 15/15)
    passed, total, _ = evaluate_smoke_test(pipeline)
    assert total == 15
    assert passed >= 11
