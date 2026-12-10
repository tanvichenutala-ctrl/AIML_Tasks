"""AI10 Production-Ready FastAPI Service: GET /health, POST /ask, POST /ask/stream."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ai_lab.ai05_advanced_rag import BM25Retriever, chunk_recursive_800_100
from ai_lab.ai10_reliability import (
    CircuitBreaker,
    RateLimitExceededError,
    SlidingWindowRateLimiter,
    call_with_reliability,
)
from ai_lab.llm_client import (
    LLMClient,
    build_openai_chat_payload,
    make_demo_mock_transport,
)

PROMPT_VERSION = "rag_qa_v1"
SERVICE_API_KEY = os.getenv("AI_LAB_SERVICE_TOKEN", "dev-local-token")


class AskRequest(BaseModel):
    """Validated request body for POST /ask."""

    question: str = Field(min_length=3, max_length=500)
    user_id: str = Field(default="anonymous", min_length=2, max_length=64)
    top_k: int = Field(default=3, ge=1, le=5)


class AskResponse(BaseModel):
    """Structured response from POST /ask."""

    answer: str
    cited_chunks: list[str]
    model_used: str
    degraded: bool
    prompt_version: str


class HealthResponse(BaseModel):
    """Health & readiness payload for GET /health."""

    status: str
    circuit_state: str
    prompt_version: str
    indexed_chunks: int


def _default_llm_client() -> LLMClient:
    if os.getenv("GEMINI_API_KEY"):
        return LLMClient()

    def _mock_handler(payload: dict[str, Any]) -> dict[str, Any]:
        user_msg = payload["messages"][-1]["content"]
        first_chunk = user_msg.splitlines()[0] if user_msg else ""
        return build_openai_chat_payload(content=f"Grounded answer: {first_chunk}")

    return LLMClient(
        api_key="mock-key", transport=make_demo_mock_transport(_mock_handler)
    )


def create_app(
    *,
    client: LLMClient | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    service_token: str | None = None,
) -> FastAPI:
    """Application factory so tests and uvicorn share the exact configuration."""
    app = FastAPI(title="AI Lab Policy Assistant", version="1.0.0")
    chunks = chunk_recursive_800_100()
    bm25 = BM25Retriever(chunks)
    llm = client or _default_llm_client()
    limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=20, window_seconds=60.0
    )
    cb = circuit_breaker or CircuitBreaker(failure_threshold=3, recovery_seconds=30.0)
    expected_token = service_token if service_token is not None else SERVICE_API_KEY

    def _verify_auth(x_api_key: str | None) -> None:
        if expected_token and x_api_key != expected_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            circuit_state=cb.state,
            prompt_version=PROMPT_VERSION,
            indexed_chunks=len(chunks),
        )

    @app.post("/ask", response_model=AskResponse)
    async def ask(
        req: AskRequest,
        x_api_key: str | None = Header(default=None),
    ) -> AskResponse:
        _verify_auth(x_api_key)
        try:
            limiter.check_and_record(req.user_id)
        except RateLimitExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
            ) from exc

        hits = bm25.search(req.question, top_k=req.top_k)
        ctx_chunks = [chunks[i] for i, _ in hits]
        ctx_block = "\n".join(f"[{c.chunk_id}] {c.text}" for c in ctx_chunks)
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer strictly from context and cite [chunk_id], "
                    "or reply 'Not found in the provided policy documents.'"
                ),
            },
            {"role": "user", "content": f"{ctx_block}\nQuestion: {req.question}"},
        ]

        res = await asyncio.to_thread(
            call_with_reliability,
            llm,
            messages=messages,
            circuit=cb,
        )
        return AskResponse(
            answer=res.content,
            cited_chunks=[c.chunk_id for c in ctx_chunks],
            model_used=res.model_used,
            degraded=res.degraded,
            prompt_version=PROMPT_VERSION,
        )

    @app.post("/ask/stream")
    async def ask_stream(
        req: AskRequest,
        x_api_key: str | None = Header(default=None),
    ) -> StreamingResponse:
        _verify_auth(x_api_key)
        ans = await ask(req, x_api_key=x_api_key)

        async def _token_stream() -> AsyncIterator[str]:
            for word in ans.answer.split():
                yield f"data: {word} \n\n"

        return StreamingResponse(_token_stream(), media_type="text/event-stream")

    return app


app = create_app()
