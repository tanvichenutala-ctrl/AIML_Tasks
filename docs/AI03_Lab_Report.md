# AI03 Lab Report — LLM Ticket Classifier vs Day 10 ML Baseline

## 1. Setup & Evaluation Protocol
- **Dataset:** `data/tickets.csv` (800 instructor-provided support tickets, 4 classes: `Low`, `Medium`, `High`, `Critical`).
- **Split:** Exact same stratified 75/25 split (`seed=42`) used in Day 10 (`AI02`): 600 train / 200 test.
- **Prompt Templates:** Versioned in `prompts/ticket_classifier_v1.md` and `prompts/ticket_classifier_v2.md`.
- **Dynamic Few-Shot Selection:** `DynamicFewShotSelector` uses TF-IDF cosine similarity over the **600-ticket training split only** (zero test-set leakage) to pick the top-3 similar examples per ticket.
- **Model:** `gemini-3.5-flash-lite` via Gemini's native `v1beta/models/{model}:generateContent` REST endpoint (`src/ai_lab/llm_client.py`) with 429/5xx exponential backoff retries.

## 2. Live Comparison Table (`N=10` Test Slice, `gemini-3.5-flash-lite`)
> **Note:** On the full `N=200` test split, the Day 10 ML Baseline achieves `0.9050` Accuracy and `0.9027` Macro-F1 at `$0.0000` / 1k and `0.68 ms` p95 latency. For live Gemini free-tier evaluation without hitting RPM quotas, all three variants were compared head-to-head on the first `N=10` stratified test tickets:

| Variant | N | Accuracy | Macro-F1 | Cost / 1k ($) | p95 Latency (ms) | Errors |
|---|---:|---:|---:|---:|---:|---:|
| ML Baseline (TF-IDF + LR) | 10 | 1.0000 | 1.0000 | $0.0000 | 0.64 | 0 |
| Zero-Shot LLM (`gemini-3.5-flash-lite`) | 10 | 0.6000 | 0.4667 | $0.0262 | 2001.84 | 0 |
| Few-Shot LLM (`k=3`, `gemini-3.5-flash-lite`) | 10 | 0.9000 | 0.8810 | $0.0346 | 1402.78 | 0 |

## 3. Activity Results Summary (Live `GEMINI_API_KEY`)
- **Activity 1 (2 models × `temp=0.0` / `1.0`):**
  - `gemini-3.5-flash-lite`: `76–80` tokens, `1031.69–1544.66 ms`, `$0.00001560–$0.00001680` per call.
  - `gemma-4-26b-a4b-it`: `442–510` total tokens (including reasoning), `9868.88–11487.52 ms`, `$0.00002820–$0.00003060` per call.
- **Activity 2A (20-Ticket Pydantic Extraction):** `20/20 (100.0%)` valid `ExtractedTicket` objects (`>= 95%` pass bar), `$0.00076296` total cost.
- **Activity 2B (`ExtractedInvoice` + Tool Round Trip):** `get_exchange_rate(EUR) -> 1.08` -> `{"vendor":"CloudHost GmbH","invoice_number":"INV-2026-042","currency":"EUR","amount":250.0,"amount_usd":270.0}`.
- **Activity 3 (Versioned Prompt Templates + Dynamic Few-Shot):** `5/5` test tickets matched ground-truth priority across `v1` and `v2`.

## 4. Recommendation & Trade-Offs
- **Keep the Day 10 ML Baseline (`TF-IDF + LogisticRegression`) as the default production classifier:**
  - It achieves **90.50% accuracy on all 200 test tickets** (**100% on the 10-ticket live slice**) at **$0.00 / 1k tickets** and **< 1 ms p95 latency** locally, with zero external API dependencies or 429 rate-limit risk.
- **Dynamic Few-Shot (`k=3`) dramatically improves the LLM over Zero-Shot:**
  - Adding 3 similar training examples boosted `gemini-3.5-flash-lite` accuracy from **60.0% to 90.0%** (`Macro-F1 0.4667 -> 0.8810`) for only **$0.0084 more per 1k tickets** (`$0.0262 -> $0.0346`).
- **Recommended Hybrid Architecture:** Route high-confidence tickets through the local ML baseline (`$0`, `<1 ms`), and escalate only low-confidence or ambiguous tickets to **Few-Shot `gemini-3.5-flash-lite`** when structured explanations or unseen phrasing require semantic reasoning.
