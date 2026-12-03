# Seanergy Track 06 — AI01 — First hands-on day (Curriculum Day 9)
## Python for AI Engineering & ML Fundamentals

This package starts at **AI01**, as requested. It intentionally skips the earlier CF01/common-foundation activities.

### Day objectives
- Create a reproducible Python project with `uv`.
- Use Pydantic models, validation and JSON serialization.
- Understand async I/O and compare sequential versus concurrent work.
- Distinguish supervised and unsupervised learning.
- Explain classification, regression, train/test evaluation and overfitting.

### Required tools (from the curriculum)
Python 3.12, `uv`, Pydantic, `httpx`, `pytest`, `ruff`, and an AI coding assistant (Antigravity or VS Code).

### Open and run
1. Extract the ZIP.
2. Open this folder in Antigravity or VS Code.
3. Read `ANTIGRAVITY_PROMPT.md`.
4. In a terminal opened at this folder, run:
   ```bash
   uv sync
   uv run pytest
   uv run python -m ai_lab.pydantic_demo
   uv run python -m ai_lab.async_demo
   ```
5. Complete the learning activities and workbook in `docs/`.
6. Capture genuine terminal/editor/video activity screenshots into `screenshots/`.

If `uv` is not installed, install it using the official instructions at https://docs.astral.sh/uv/ and reopen the terminal.

### Important
- No API key is required. The async exercise uses simulated I/O, not paid model calls.
- Do not paste secrets into code or screenshots.
- The notebook/activity results and self-ratings must be completed by the learner. Do not invent evidence.
