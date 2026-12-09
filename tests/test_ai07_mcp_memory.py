"""Deterministic unit tests for AI07 MCP server/client, memory, and supervisor."""

from __future__ import annotations

import json
from pathlib import Path

from ai_lab.ai07_mcp_server import MCPClientSession, MCPHelpdeskServer
from ai_lab.ai07_memory_multiagent import (
    ConversationMemory,
    LongTermMemoryStore,
    SupervisorOrchestrator,
)


def test_mcp_server_tools_resources_auth_and_approval() -> None:
    server = MCPHelpdeskServer(auth_token="secret-123", use_mock_embeddings=True)

    # Unauthorized call rejected
    bad_client = MCPClientSession(server=server, auth_token="wrong-token")
    unauth = bad_client.rpc("tools/list")
    assert "error" in unauth

    # Authorized client lists 3 tools + 1 resource and calls them
    client = MCPClientSession(server=server, auth_token="secret-123")
    tools = client.rpc("tools/list")["result"]["tools"]
    assert {t["name"] for t in tools} == {"search_kb", "get_ticket", "create_ticket"}

    resources = client.rpc("resources/list")["result"]["resources"]
    assert resources[0]["uri"] == "policy://catalog"

    cat_text = client.rpc("resources/read", {"uri": "policy://catalog"})["result"][
        "contents"
    ][0]["text"]
    assert "hr_leave_policy.md" in cat_text

    kb = client.rpc(
        "tools/call",
        {"name": "search_kb", "arguments": {"query": "annual leave", "top_k": 2}},
    )
    assert kb["result"]["isError"] is False
    assert "hr_leave_policy" in kb["result"]["content"][0]["text"]

    # Unapproved write blocked; approved write succeeds
    blocked = client.rpc(
        "tools/call",
        {
            "name": "create_ticket",
            "arguments": {
                "title": "Printer offline",
                "priority": "Low",
                "approved": False,
            },
        },
    )
    assert blocked["result"]["isError"] is True
    assert "BLOCKED_UNAPPROVED_WRITE" in blocked["result"]["content"][0]["text"]

    approved = client.rpc(
        "tools/call",
        {
            "name": "create_ticket",
            "arguments": {
                "title": "Printer offline",
                "priority": "Low",
                "approved": True,
            },
        },
    )
    assert approved["result"]["isError"] is False
    created = json.loads(approved["result"]["content"][0]["text"])
    assert created["created_ticket_id"].startswith("IT-")


def test_conversation_compaction_and_long_term_memory(tmp_path: Path) -> None:
    mem = ConversationMemory(max_recent_turns=4, token_budget=60)
    for i in range(6):
        mem.add_turn("user", f"Turn {i}: my employee ID is EMP-402 on macOS.")
        mem.add_turn("assistant", f"Acknowledged turn {i} for EMP-402.")

    assert len(mem.recent_turns) <= 4
    assert mem.total_tokens() <= 75
    assert any("EMP-402" in fact for fact in mem.summary_facts)

    ltm = LongTermMemoryStore(db_path=tmp_path / "ltm.db", use_mock_embeddings=True)
    ltm.save_fact("Employee EMP-402 uses a macOS laptop.")
    ltm.save_fact("Travel meals are capped at $60 per day.")
    recalled = ltm.recall("Which laptop OS does EMP-402 use?", top_k=1)
    assert "macOS" in recalled[0][0]


def test_supervisor_routes_researcher_and_math_workers() -> None:
    sup = SupervisorOrchestrator()
    r1 = sup.handle("Calculate 60 * 5 + 500.")
    r2 = sup.handle("What is the home office stipend amount?")
    r3 = sup.handle("Compute (14 + 6) * 3.")

    assert r1.worker == "math" and "800" in r1.output
    assert r2.worker == "researcher" and "500" in r2.output
    assert r3.worker == "math" and "60" in r3.output
