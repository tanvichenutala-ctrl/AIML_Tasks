"""AI07 Activity 1 & Lab: JSON-RPC 2.0 MCP Server & Client (stdio + in-process).

Exposes 3 tools (search_kb, get_ticket, create_ticket) + 1 resource
(policy://catalog) with Pydantic input validation, auth token verification,
and approval enforcement for write tools.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from ai_lab.ai04_embeddings import cosine_similarity, embed
from ai_lab.ai04_vector_store import DEFAULT_POLICIES_DIR
from ai_lab.ai05_advanced_rag import (
    BM25Retriever,
    chunk_recursive_800_100,
    reciprocal_rank_fusion,
)
from ai_lab.ai06_helpdesk_agent import (
    CheckTicketInput,
    CreateTicketInput,
    MockITHelpdeskBackend,
)


class SearchKBInput(BaseModel):
    """Input schema for search_kb MCP tool."""

    query: str = Field(min_length=2)
    top_k: int = Field(default=3, ge=1, le=5)


class MCPCreateTicketInput(CreateTicketInput):
    """Write tool input requiring explicit approval flag."""

    approved: bool = False


class MCPHelpdeskServer:
    """Minimal MCP-compatible JSON-RPC 2.0 server with least-privilege controls."""

    def __init__(
        self,
        *,
        auth_token: str | None = None,
        policies_dir: Path = DEFAULT_POLICIES_DIR,
        use_mock_embeddings: bool = True,
    ) -> None:
        self.auth_token = auth_token
        self.policies_dir = policies_dir
        self.use_mock_embeddings = use_mock_embeddings
        self.backend = MockITHelpdeskBackend()
        self._chunks = chunk_recursive_800_100(policies_dir)
        self._vecs = embed([c.text for c in self._chunks], use_mock=use_mock_embeddings)
        self._bm25 = BM25Retriever(self._chunks)

    def _check_auth(self, params: dict[str, Any]) -> str | None:
        if self.auth_token is None:
            return None
        if params.get("auth_token") != self.auth_token:
            return "UNAUTHORIZED: Invalid or missing MCP auth_token."
        return None

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Process a single JSON-RPC 2.0 MCP request."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "ai-lab-helpdesk-mcp", "version": "1.0.0"},
                    "capabilities": {"tools": {}, "resources": {}},
                },
            }

        auth_err = self._check_auth(params)
        if auth_err:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32001, "message": auth_err},
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": [
                        {
                            "name": "search_kb",
                            "description": (
                                "Hybrid BM25+Vector RAG search over policy docs."
                            ),
                            "inputSchema": SearchKBInput.model_json_schema(),
                        },
                        {
                            "name": "get_ticket",
                            "description": "Read-only lookup of an IT ticket by ID.",
                            "inputSchema": CheckTicketInput.model_json_schema(),
                        },
                        {
                            "name": "create_ticket",
                            "description": (
                                "Create an IT ticket (requires approved=True)."
                            ),
                            "inputSchema": MCPCreateTicketInput.model_json_schema(),
                        },
                    ]
                },
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": "policy://catalog",
                            "name": "Synthetic HR & IT Policy Catalog",
                            "mimeType": "application/json",
                        }
                    ]
                },
            }

        if method == "resources/read":
            uri = params.get("uri")
            if uri != "policy://catalog":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown resource: {uri}"},
                }
            files = sorted(p.name for p in self.policies_dir.glob("*.md"))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": json.dumps(
                                {"policies": files, "chunks": len(self._chunks)}
                            ),
                        }
                    ]
                },
            }

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            text_out, is_error = self._call_tool(name, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text_out}],
                    "isError": is_error,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _call_tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        try:
            if name == "search_kb":
                parsed = SearchKBInput.model_validate(args)
                q_vec = embed([parsed.query], use_mock=self.use_mock_embeddings)[0]
                v_scored = sorted(
                    (
                        (i, cosine_similarity(q_vec, v))
                        for i, v in enumerate(self._vecs)
                    ),
                    key=lambda x: x[1],
                    reverse=True,
                )
                b_top = [i for i, _ in self._bm25.search(parsed.query, top_k=5)]
                v_top = [i for i, _ in v_scored[:5]]
                fused = reciprocal_rank_fusion([v_top, b_top], top_k=parsed.top_k)
                hits = [
                    {"chunk_id": self._chunks[i].chunk_id, "text": self._chunks[i].text}
                    for i, _ in fused
                ]
                return json.dumps(hits), False

            if name == "get_ticket":
                parsed_t = CheckTicketInput.model_validate(args)
                return self.backend.check_ticket(parsed_t), False

            if name == "create_ticket":
                parsed_c = MCPCreateTicketInput.model_validate(args)
                if not parsed_c.approved:
                    return (
                        "BLOCKED_UNAPPROVED_WRITE: create_ticket requires "
                        "approved=True.",
                        True,
                    )
                return (
                    self.backend.create_ticket(
                        CreateTicketInput(
                            title=parsed_c.title, priority=parsed_c.priority
                        )
                    ),
                    False,
                )

            return f"Unknown tool: {name}", True
        except ValidationError as exc:
            return f"VALIDATION_ERROR: {exc}", True


class MCPClientSession:
    """Lightweight MCP JSON-RPC client supporting stdio subprocess or in-process."""

    def __init__(
        self,
        *,
        server: MCPHelpdeskServer | None = None,
        auth_token: str | None = None,
    ) -> None:
        self._server = server
        self._auth_token = auth_token
        self._next_id = 1

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload_params = dict(params or {})
        if self._auth_token is not None and method != "initialize":
            payload_params["auth_token"] = self._auth_token
        req = {
            "jsonrpc": "2.0",
            "id": self._next_id,
            "method": method,
            "params": payload_params,
        }
        self._next_id += 1
        if self._server is not None:
            return self._server.handle_request(req)
        raise RuntimeError("No server bound to MCPClientSession.")


def serve_stdio() -> None:
    """Run MCP server reading newline-delimited JSON-RPC 2.0 over stdin/stdout."""
    token = os.getenv("MCP_AUTH_TOKEN") or None
    server = MCPHelpdeskServer(auth_token=token, use_mock_embeddings=True)
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        resp = server.handle_request(json.loads(raw))
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


def run_stdio_smoke_check() -> list[dict[str, Any]]:
    """Spawn this module with --stdio and send real MCP JSON-RPC requests."""
    env = dict(os.environ)
    env["MCP_AUTH_TOKEN"] = "lab-secret-token"
    proc = subprocess.Popen(
        [sys.executable, "-m", "ai_lab.ai07_mcp_server", "--stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {"auth_token": "lab-secret-token"},
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "policy://catalog", "auth_token": "lab-secret-token"},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "search_kb",
                "arguments": {"query": "annual leave carryover", "top_k": 2},
                "auth_token": "lab-secret-token",
            },
        },
    ]
    assert proc.stdin is not None and proc.stdout is not None
    responses: list[dict[str, Any]] = []
    for req in requests:
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        responses.append(json.loads(proc.stdout.readline()))
    proc.stdin.close()
    proc.wait(timeout=10)
    return responses


def main() -> None:
    mode: Literal["demo", "stdio"] = "stdio" if "--stdio" in sys.argv else "demo"
    if mode == "stdio":
        serve_stdio()
        return

    print("=== AI07 Activity 1 & Lab: MCP Server + Client Demo ===")
    server = MCPHelpdeskServer(auth_token="lab-secret-token", use_mock_embeddings=True)
    client = MCPClientSession(server=server, auth_token="lab-secret-token")

    init_res = client.rpc("initialize")
    tools_res = client.rpc("tools/list")
    res_list = client.rpc("resources/list")
    res_read = client.rpc("resources/read", {"uri": "policy://catalog"})
    kb_res = client.rpc(
        "tools/call",
        {
            "name": "search_kb",
            "arguments": {"query": "home office stipend", "top_k": 1},
        },
    )
    ticket_res = client.rpc(
        "tools/call",
        {"name": "get_ticket", "arguments": {"ticket_id": "IT-101"}},
    )
    blocked_res = client.rpc(
        "tools/call",
        {
            "name": "create_ticket",
            "arguments": {"title": "VPN broken", "priority": "High", "approved": False},
        },
    )

    print("1. initialize:", init_res["result"]["serverInfo"])
    print("2. tools/list:", [t["name"] for t in tools_res["result"]["tools"]])
    print("3. resources/list:", [r["uri"] for r in res_list["result"]["resources"]])
    print("4. resources/read:", res_read["result"]["contents"][0]["text"])
    print("5. call search_kb:", kb_res["result"]["content"][0]["text"][:140] + "...")
    print("6. call get_ticket:", ticket_res["result"]["content"][0]["text"])
    print(
        "7. call create_ticket(approved=False):",
        blocked_res["result"]["content"][0]["text"],
    )


if __name__ == "__main__":
    main()
