# `ai_lab` — Applied AI Engineering & ML Pipeline Suite

A modular Python 3.12+ (`src`-layout) engineering repository implementing classic machine learning baselines, LLM API integrations with structured outputs and tool calling, and a from-scratch Retrieval-Augmented Generation (RAG) pipeline.

---

## Architecture & Modules

| Module | Scope | Key Components |
|---|---|---|
| **AI01 — Core Engineering** | Data validation, async I/O, resilient HTTP, overfitting diagnostics | `ticket.py`, `config.py`, `client.py`, `async_demo.py`, `ml_overfitting.py` |
| **AI02 — Supervised ML** | Train/CV/test evaluation, thresholding, ticket priority baseline | `ml_workflow.py`, `ticket_classifier.py`, `data/tickets.csv`, `docs/AI02_Model_Card.md` |
| **AI03 — LLM APIs & Prompting** | Gemini REST client, Pydantic extraction + retries, tool calling, dynamic few-shot prompting, LLM vs. ML benchmark | `llm_client.py`, `ai03_llm_fundamentals.py`, `ai03_structured_tools.py`, `ai03_prompt_templates.py`, `ai03_lab_eval.py`, `prompts/ticket_classifier_v*.md`, `docs/AI03_Lab_Report.md` |
| **AI04 — Embeddings & RAG** | Batched embeddings with SHA-256 disk cache, persistent SQLite vector store with metadata filters, cited RAG with refusal | `ai04_embeddings.py`, `ai04_vector_store.py`, `ai04_rag.py`, `data/policies/*.md`, `prompts/rag_qa_v1.md`, `docs/AI04_Lab_Report.md` |

---

## Repository Structure

```text
.
├── data/
│   ├── policies/                 # Synthetic HR & IT policy Markdown corpus (AI04)
│   └── tickets.csv               # Labelled 800-row support ticket dataset (AI02/AI03)
├── docs/
│   ├── AI02_Model_Card.md        # Verified baseline model card
│   ├── AI03_Lab_Report.md        # LLM vs. ML benchmark & trade-off analysis
│   └── AI04_Lab_Report.md        # Embeddings, vector store & RAG evaluation report
├── prompts/
│   ├── rag_qa_v1.md              # Grounded policy Q&A prompt template
│   ├── ticket_classifier_v1.md   # Ticket triage prompt v1
│   └── ticket_classifier_v2.md   # Ticket triage prompt v2
├── src/ai_lab/                   # Application modules
├── tests/                        # Deterministic unit & integration test suite
└── pyproject.toml                # Project metadata, dependencies, and Ruff/Pytest config
```

---

## Prerequisites & Setup

- **Python:** `>=3.12`
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/) (or standard `venv` + `pip`)

Install dependencies:

```bash
uv sync
```

### Optional Environment Configuration (Live Gemini Runs)

All unit tests and `--mock` workflows run offline with zero credentials. To execute AI03/AI04 modules against the live Google Gemini API, export your API key (do not commit `.env` or secrets):

```powershell
$env:GEMINI_API_KEY = "<your-gemini-api-key>"
```

---

## Usage

### Run the Test Suite & Linter

```bash
uv run ruff check .
uv run pytest -v
```

*(On Windows environments where `.venv\Scripts\pytest.exe` is restricted by policy, invoke Python 3.12 directly with `PYTHONPATH="$PWD\src;$PWD\.venv\Lib\site-packages"`.)*

### Run Individual Modules

```bash
# AI01
python -m ai_lab.pydantic_demo
python -m ai_lab.async_demo
python -m ai_lab.ml_overfitting

# AI02
python -m ai_lab.ml_workflow
python -m ai_lab.ticket_classifier

# AI03 (add --mock for offline deterministic mode)
python -m ai_lab.ai03_llm_fundamentals --models gemini-3.5-flash-lite gemma-4-26b-a4b-it
python -m ai_lab.ai03_structured_tools
python -m ai_lab.ai03_prompt_templates
python -m ai_lab.ai03_lab_eval --limit 10

# AI04 (add --mock for offline deterministic mode)
python -m ai_lab.ai04_embeddings
python -m ai_lab.ai04_vector_store
python -m ai_lab.ai04_rag
```

---

## Engineering Standards

- **Type Safety & Validation:** Strict Python 3.12 type hints and Pydantic v2 models (`ConfigDict`, `Field`, `model_validate_json`).
- **Deterministic Testing:** All 27 tests in `tests/` use mocked HTTP transports (`httpx.MockTransport`) and local fixtures—no external network calls or credentials required.
- **Code Style:** Enforced via `ruff` (`line-length = 88`, rules `E`, `F`, `I`, `B`).
- **Data Hygiene:** Local build outputs, caches, and vector databases under `artifacts/` are gitignored; no PII or API secrets are stored in the repository.
