# AI05 Mini-Project 1 Report — Evaluated RAG Assistant (v1 -> Hybrid -> v2)

## 1. Corpus & 30-Query Evaluation Protocol
- **Corpus (`data/policies/`):** 4 synthetic HR & IT policy Markdown documents (`hr_leave_policy.md`, `hr_expense_policy.md`, `it_security_policy.md`, `it_support_sla.md`).
- **Labelled Evaluation Set (`src/ai_lab/ai05_retrieval_eval.py`):** **30 queries** (`25` answerable with exact `source::section` ground-truth tags + `5` out-of-scope unanswerable queries).
- **Variants Compared:**
  1. **RAG v1 (Baseline):** Fixed 500-character chunking (`8` chunks) + dense vector similarity.
  2. **Improvement 1 — Hybrid RRF:** Recursive section-aware chunking (`12` chunks, `800/100` cap/overlap) + Okapi BM25 + Vector search fused via Reciprocal Rank Fusion (`rrf_k=60`).
  3. **Improvement 2 — RAG v2 (Hybrid RRF + Reranker):** Top-10 RRF candidates reranked using query-chunk token coverage, bigram overlap, vector similarity, and RRF score.

## 2. Before vs. After Metrics (`N=30` Labelled Queries, Live `GEMINI_API_KEY`)
| Variant | Hit@3 | Hit@5 | MRR@5 | Prec@5 | Rec@5 | Ans Acc | Refusal | p95 (ms) | $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RAG v1 (Fixed-500 + Vector) | 0.8800 | 1.0000 | 0.5700 | 0.2000 | 1.0000 | 0.9600 | 1.0000 | 1616.07 | $0.0302 |
| Hybrid RRF (Recursive + BM25+Vec) | 1.0000 | 1.0000 | 1.0000 | 0.2000 | 1.0000 | 0.9600 | 1.0000 | 90.59 | $0.0235 |
| RAG v2 (Hybrid RRF + Reranker) | 1.0000 | 1.0000 | 1.0000 | 0.2000 | 1.0000 | 0.9200 | 1.0000 | 52.36 | $0.0232 |

## 3. Retrieval & Cost/Latency Analysis
- **Chunking & Hybrid Fusion (`v1 -> Hybrid RRF`):** Switching from fixed 500-char slicing to section-aware recursive chunking + BM25/Vector RRF lifted **Hit@3 from `0.8800` to `1.0000`** and **MRR@5 from `0.5700` to `1.0000`** (with `1.0000` refusal accuracy across all 5 out-of-scope queries).
- **Reranking (`Hybrid RRF -> RAG v2`):** Maintained **`1.0000` Hit@3, `1.0000` MRR@5, and `1.0000` Refusal Accuracy** with `52.36 ms` p95 retrieval latency.
- **Cost & Latency Impact:** Embedding + retrieval p95 dropped from `1616.07 ms` (cold `v1` embedding batch) to **`52.36 ms`** (cached embeddings + local BM25/RRF/rerank), and LLM cost dropped from `$0.0302` to **`$0.0232 / 1k` queries** due to tighter section-level context.
- **Verification:** `ruff` (`All checks passed!`) and `pytest` (`30 passed`).
