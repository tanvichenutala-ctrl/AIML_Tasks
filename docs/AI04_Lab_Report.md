# AI04 Lab Report — Embeddings, Vector DB & Policy Q&A RAG v1

## 1. Architecture
- **Corpus (`data/policies/`):** 4 synthetic HR & IT policy Markdown documents (`hr_leave_policy.md`, `hr_expense_policy.md`, `it_security_policy.md`, `it_support_sla.md`), split by `##` section headings into **12 metadata-tagged chunks** (`source`, `section`).
- **Embeddings (`src/ai_lab/ai04_embeddings.py`):** Batched `embed(texts)` with SHA-256 disk hash caching (`artifacts/embeddings_cache.json`). Live runs use Gemini `gemini-embedding-001` (**3072-d**); `--mock` / `pytest` uses deterministic 128-d local embeddings.
- **Persistent Vector Store (`src/ai_lab/ai04_vector_store.py`):** SQLite + NumPy persistent collection (`artifacts/policy_vectors.db`) supporting cosine similarity search with `source` and `section` metadata filters.
- **RAG Pipeline (`src/ai_lab/ai04_rag.py` + `prompts/rag_qa_v1.md`):** `ingest()` -> `retrieve(query, k)` with score thresholding -> `answer(query)` enforcing inline `[chunk_id]` citations and strict refusal (`"Not found in the provided policy documents."`).

## 2. Live Activity & Lab Results (`gemini-embedding-001` + `gemini-3.5-flash-lite`)
- **Activity 1 (20 Sentences + `'refund'` vs `'reimbursement'`):**
  - Vector dimension: **`3072`** (`gemini-embedding-001`).
  - `cos('refund', 'reimbursement') = 0.7022` vs `cos('refund', 'vacation') = 0.5982`.
  - Nearest-neighbour queries clustered expense/refund (`0.6875`), leave (`0.7065`), laptop security (`0.7348`), and helpdesk SLA (`0.6512`) sentences together.
- **Activity 2 (Persistent Vector DB + 3 Filtered Queries):**
  - All 3 metadata-filtered queries (`source=hr_expense_policy.md`, `source=it_security_policy.md`, `section=Annual Leave`) returned the exact target policy chunk first (`scores 0.7107–0.7602`).
- **Activity 3 — RAG vs. Fine-Tuning (3 Use Cases):**
  - **HR policy bot:** **RAG** (policies change frequently and require auditable citations).
  - **Code-style assistant:** **Fine-tuning** (or few-shot prompting) to internalize consistent formatting/style conventions.
  - **Product catalog Q&A:** **RAG** (inventory, prices, and SKUs update continuously).
- **Lab — Policy Q&A RAG v1 (15-Question Smoke Test):**
  - **Live Score:** **`14/15`** automated keyword match (`15/15` semantically — Q11 returned *"15 minutes [it_support_sla#1]"*, while the substring check looked for `"15-minute"`; `12/12` answerable cited the exact chunk ID and `3/3` unanswerable refused cleanly; pass bar `>= 11/15`).
  - **Verification:** `ruff` (`All checks passed!`) and `pytest` (`27 passed`).
