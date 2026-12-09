# AI05 Mini-Project 1 Report — Evaluated RAG Assistant (v1 -> Hybrid -> v2)

## 1. Corpus & 30-Query Evaluation Protocol
- **Corpus (`data/policies/`):** 4 synthetic HR & IT policy Markdown documents (`hr_leave_policy.md`, `hr_expense_policy.md`, `it_security_policy.md`, `it_support_sla.md`).
- **Labelled Evaluation Set (`src/ai_lab/ai05_retrieval_eval.py`):** **30 queries** (`25` answerable with exact `source::section` ground-truth tags + `5` out-of-scope unanswerable queries).
- **Variants Compared:**
  1. **RAG v1 (Baseline):** Fixed 500-character chunking (`8` chunks) + dense vector similarity.
  2. **Improvement 1 — Hybrid RRF:** Recursive section-aware chunking (`12` chunks, `800/100` cap/overlap) + Okapi BM25 + Vector search fused via Reciprocal Rank Fusion (`rrf_k=60`).
  3. **Improvement 2 — RAG v2 (Hybrid RRF + Reranker):** Top-10 RRF candidates reranked using query-chunk token coverage, bigram overlap, vector similarity, and RRF score.

## 2. Before vs. After Metrics (`N=30` Labelled Queries, `--mock`)
| Variant | Hit@3 | Hit@5 | MRR@5 | Prec@5 | Rec@5 | Ans Acc | Refusal | p95 (ms) | $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RAG v1 (Fixed-500 + Vector) | 0.7600 | 0.9600 | 0.4413 | 0.1920 | 0.9600 | 0.9200 | 0.8000 | 27.13 | $0.0231 |
| Hybrid RRF (Recursive + BM25+Vec) | 1.0000 | 1.0000 | 0.9800 | 0.2000 | 1.0000 | 1.0000 | 0.8000 | 26.63 | $0.0231 |
| RAG v2 (Hybrid RRF + Reranker) | 1.0000 | 1.0000 | 1.0000 | 0.2000 | 1.0000 | 1.0000 | 0.8000 | 26.77 | $0.0231 |

## 3. Retrieval & Cost/Latency Analysis
- **Chunking & Hybrid Fusion (`v1 -> Hybrid RRF`):** Switching from fixed 500-char slicing to section-aware recursive chunking + BM25/Vector RRF lifted **Hit@3 from `0.7600` to `1.0000`**, **MRR@5 from `0.4413` to `0.9800`**, and **Answer Accuracy from `0.9200` to `1.0000`**.
- **Reranking (`Hybrid RRF -> RAG v2`):** Adding the lightweight reranker pushed **MRR@5 from `0.9800` to `1.0000`** (every relevant chunk ranked #1 across all 25 answerable queries).
- **Cost & Latency Impact:** Retrieval p95 stayed under **`27 ms`** (`26.77 ms` vs `27.13 ms` baseline) with **$0.00 extra LLM cost** (`$0.0231 / 1k` queries unchanged) because BM25, RRF, and feature reranking run locally in-process.
- **Verification:** `ruff` (`All checks passed!`) and `pytest` (`30 passed`).
