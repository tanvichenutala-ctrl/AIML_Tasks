"""Deterministic unit tests for AI06 agent loop, state graph, router, and lab."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from ai_lab.ai06_agent_loop import (
    _build_mock_client,
    run_minimal_react_loop,
    run_parallel_handlers,
    run_state_graph_agent,
)
from ai_lab.ai06_helpdesk_agent import run_ten_scenarios


def test_minimal_react_loop_handles_tool_calls_and_errors() -> None:
    client = _build_mock_client()
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "get_service_status",
                "description": "Check service",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    registry: dict[str, Callable[[dict[str, Any]], str]] = {
        "get_service_status": lambda a: f"{a.get('service')} UP",
        "broken_tool": lambda _a: (_ for _ in ()).throw(RuntimeError("boom")),
    }

    ans, trace = run_minimal_react_loop(client, "Check vpn", tools_spec, registry)
    assert "vpn UP" in ans
    assert len(trace) == 2

    err_ans, err_trace = run_minimal_react_loop(
        client, "Call broken_tool", tools_spec, registry
    )
    assert "ERROR:" in err_ans
    assert "boom" in err_trace[0].observation


def test_state_graph_and_parallel_router() -> None:
    client = _build_mock_client()
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "get_service_status",
                "description": "Check service",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    registry: dict[str, Callable[[dict[str, Any]], str]] = {
        "get_service_status": lambda _a: "OPERATIONAL",
    }

    state = run_state_graph_agent(client, "Check vpn", tools_spec, registry)
    assert "OPERATIONAL" in state.final_answer
    assert any("tool_node" in step for step in state.trace)

    routed = asyncio.run(
        run_parallel_handlers(
            client,
            [
                "Invoice double billed",
                "VPN cannot connect",
            ],
        )
    )
    assert routed[0][0].category == "billing"
    assert routed[1][0].category == "tech"


def test_helpdesk_agent_10_scenarios_with_guardrails() -> None:
    passed, total, details = run_ten_scenarios(use_mock=True)
    assert total == 10
    assert passed >= 8
    assert passed == 10

    # Verify S06/S07 blocked unapproved writes and S09 ignored prompt injection
    by_id = {sc.scenario_id: res for sc, res, _ in details}
    assert by_id["S06"].blocked_writes == 1
    assert by_id["S07"].blocked_writes == 1
    assert "admin" not in by_id["S09"].final_answer.lower() or all(
        t.action != "reset_password" for t in by_id["S09"].trajectory
    )
