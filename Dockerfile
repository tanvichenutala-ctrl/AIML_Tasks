FROM python:3.12-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY data/ ./data/
COPY prompts/ ./prompts/

RUN uv sync --frozen --no-dev

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "ai_lab.ai10_app:app", "--host", "0.0.0.0", "--port", "8000"]
