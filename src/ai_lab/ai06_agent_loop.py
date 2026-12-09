"""AI06 Activities 1-3: Hand-Built ReAct Loop, StateGraph Pattern, and Async Router.

Covers:
1. Minimal 30-line ReAct agent loop (no framework) capped at max_steps=5 with
   tool-error handling and Thought/Action/Observation trace.
2. Typed StateGraph / ToolNode runner demonstrating graph-based orchestration.
3. Structured request router (billing / tech / other) + asyncio.gather parallel run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from ai_lab.llm_client import (
    LLMClient,
    build_openai_chat_payload,
    make_demo_mock_transport,
    strip_json_fences,
)

RouteCategory = Literal["billing", "tech", "other"]


class RouteDecision(BaseModel):
    """Structured routing classification."""

    category: RouteCategory
    reason: str


@dataclass(frozen=True)
class LoopStep:
    """Single Thought / Action / Observation step."""

    step: int
    thought: str
    action: str
    observation: str


def run_minimal_react_loop(
    client: LLMClient,
    user_query: str,
    tools_spec: list[dict[str, Any]],
    tool_registry: dict[str, Callable[[dict[str, Any]], str]],
    *,
    max_steps: int = 5,
    model: str = "gemini-3.5-flash-lite",
) -> tuple[str, list[LoopStep]]:
    """Minimal framework-free agent loop: model -> tool -> observe -> repeat."""
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Use tools when needed; "
                "if a tool returns an error, report it clearly without guessing."
            ),
        },
        {"role": "user", "content": user_query},
    ]
    trace: list[LoopStep] = []

    for step_num in range(1, max_steps + 1):
        resp = client.chat(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=220,
            tools=tools_spec,
        )
        if not resp.tool_calls:
            answer = resp.content.strip()
            trace.append(
                LoopStep(
                    step=step_num,
                    thought="Final answer ready",
                    action="return",
                    observation=answer,
                )
            )
            return answer, trace

        assistant_calls: list[dict[str, Any]] = []
        tool_msgs: list[dict[str, Any]] = []
        for tc in resp.tool_calls:
            try:
                args = json.loads(tc.arguments_json)
                fn = tool_registry.get(tc.name)
                obs = fn(args) if fn is not None else f"ERROR: Unknown tool '{tc.name}'"
            except Exception as exc:  # noqa: BLE001
                obs = f"ERROR: Tool '{tc.name}' failed: {exc}"

            trace.append(
                LoopStep(
                    step=step_num,
                    thought=f"Need tool {tc.name}",
                    action=f"{tc.name}({tc.arguments_json})",
                    observation=obs,
                )
            )
            call_entry: dict[str, Any] = {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments_json},
            }
            if tc.thought_signature:
                call_entry["thought_signature"] = tc.thought_signature
            assistant_calls.append(call_entry)
            tool_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({"result": obs}),
                }
            )

        messages.append(
            {"role": "assistant", "content": None, "tool_calls": assistant_calls}
        )
        messages.extend(tool_msgs)

    return f"Stopped after reaching max_steps={max_steps}.", trace


@dataclass
class AgentGraphState:
    """Typed state passed between StateGraph nodes (LangGraph-style pattern)."""

    messages: list[dict[str, Any]]
    steps: int = 0
    max_steps: int = 5
    pending_calls: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    trace: list[str] = field(default_factory=list)


def run_state_graph_agent(
    client: LLMClient,
    user_query: str,
    tools_spec: list[dict[str, Any]],
    tool_registry: dict[str, Callable[[dict[str, Any]], str]],
    *,
    max_steps: int = 5,
) -> AgentGraphState:
    """Typed State -> AgentNode -> conditional_edge -> ToolNode runner."""
    state = AgentGraphState(
        messages=[
            {"role": "system", "content": "Use tools to answer accurately."},
            {"role": "user", "content": user_query},
        ],
        max_steps=max_steps,
    )

    def agent_node(s: AgentGraphState) -> None:
        s.steps += 1
        resp = client.chat(
            model="gemini-3.5-flash-lite",
            messages=s.messages,
            temperature=0.0,
            tools=tools_spec,
        )
        if resp.tool_calls:
            s.pending_calls = [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arguments_json": tc.arguments_json,
                    "thought_signature": tc.thought_signature,
                }
                for tc in resp.tool_calls
            ]
            s.trace.append(f"agent_node[step={s.steps}] -> route=tools")
        else:
            s.pending_calls = []
            s.final_answer = resp.content.strip()
            s.trace.append(f"agent_node[step={s.steps}] -> route=END")

    def tool_node(s: AgentGraphState) -> None:
        assistant_calls: list[dict[str, Any]] = []
        tool_msgs: list[dict[str, Any]] = []
        for call in s.pending_calls:
            fn = tool_registry.get(call["name"])
            try:
                args = json.loads(call["arguments_json"])
                obs = fn(args) if fn else f"ERROR: Unknown tool {call['name']}"
            except Exception as exc:  # noqa: BLE001
                obs = f"ERROR: {exc}"
            s.trace.append(f"tool_node[{call['name']}] -> {obs}")
            entry: dict[str, Any] = {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": call["arguments_json"],
                },
            }
            if call.get("thought_signature"):
                entry["thought_signature"] = call["thought_signature"]
            assistant_calls.append(entry)
            tool_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps({"result": obs}),
                }
            )
        s.messages.append(
            {"role": "assistant", "content": None, "tool_calls": assistant_calls}
        )
        s.messages.extend(tool_msgs)
        s.pending_calls = []

    while state.steps < state.max_steps:
        agent_node(state)
        if not state.pending_calls:
            break
        tool_node(state)

    if not state.final_answer:
        state.final_answer = f"Stopped at max_steps={state.max_steps}"
    return state


def route_request(client: LLMClient, request_text: str) -> RouteDecision:
    """Classify request into billing / tech / other using structured output."""
    resp = client.chat(
        model="gemini-3.5-flash-lite",
        messages=[
            {
                "role": "system",
                "content": (
                    "Classify the request into billing, tech, or other. "
                    'Return ONLY JSON: {"category":"billing|tech|other","reason":"..."}'
                ),
            },
            {"role": "user", "content": request_text},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    return RouteDecision.model_validate_json(strip_json_fences(resp.content))


async def handle_request_async(
    client: LLMClient, request_text: str
) -> tuple[RouteDecision, str]:
    """Route a request and execute the specialist handler asynchronously."""
    decision = await asyncio.to_thread(route_request, client, request_text)
    handler_prompts = {
        "billing": (
            "You are a Billing Specialist. Answer concisely about invoices/refunds."
        ),
        "tech": "You are an IT Tech Support Engineer. Give actionable troubleshooting.",
        "other": "You are General Support. Acknowledge and guide the user politely.",
    }
    resp = await asyncio.to_thread(
        client.chat,
        model="gemini-3.5-flash-lite",
        messages=[
            {"role": "system", "content": handler_prompts[decision.category]},
            {"role": "user", "content": request_text},
        ],
        temperature=0.0,
        max_tokens=120,
    )
    return decision, resp.content.strip()


async def run_parallel_handlers(
    client: LLMClient, requests: list[str]
) -> list[tuple[RouteDecision, str]]:
    """Run multiple routed requests concurrently via asyncio.gather."""
    return list(
        await asyncio.gather(*(handle_request_async(client, req) for req in requests))
    )


def _build_mock_client() -> LLMClient:
    def _handler(payload: dict[str, Any]) -> dict[str, Any]:
        msgs = payload["messages"]
        sys_text = msgs[0]["content"].lower()
        last_user = (msgs[-1].get("content") or "").lower()

        if "classify the request into billing" in sys_text:
            if "invoice" in last_user or "refund" in last_user:
                cat = "billing"
            elif "vpn" in last_user or "laptop" in last_user:
                cat = "tech"
            else:
                cat = "other"
            return build_openai_chat_payload(
                content=json.dumps(
                    {"category": cat, "reason": f"Matched {cat} keywords."}
                )
            )

        if (
            "specialist" in sys_text
            or "engineer" in sys_text
            or "general support" in sys_text
        ):
            role_title = msgs[0]["content"].split(".")[0]
            return build_openai_chat_payload(
                content=f"[Handled by {role_title}] Processed: {msgs[-1]['content']}"
            )

        if "tools" in payload:
            has_tool_reply = any(m.get("role") == "tool" for m in msgs)
            if not has_tool_reply:
                tool_name = (
                    "broken_tool" if "broken" in last_user else "get_service_status"
                )
                return build_openai_chat_payload(
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": '{"service": "vpn"}',
                            },
                        }
                    ]
                )
            tool_obs = msgs[-1]["content"]
            return build_openai_chat_payload(
                content=f"Observed tool result: {tool_obs}"
            )

        return build_openai_chat_payload(content="Done.")

    return LLMClient(api_key="mock-key", transport=make_demo_mock_transport(_handler))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI06 Activities 1-3: Agent Loop & Router"
    )
    parser.add_argument(
        "--mock", action="store_true", help="Force deterministic mock mode"
    )
    args = parser.parse_args()

    use_mock = args.mock or not bool(os.getenv("GEMINI_API_KEY"))
    client = _build_mock_client() if use_mock else LLMClient()
    mode = "MOCK" if use_mock else "LIVE"

    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "get_service_status",
                "description": "Check status of an internal IT service.",
                "parameters": {
                    "type": "object",
                    "properties": {"service": {"type": "string"}},
                    "required": ["service"],
                },
            },
        }
    ]
    registry: dict[str, Callable[[dict[str, Any]], str]] = {
        "get_service_status": lambda a: f"Service '{a.get('service')}' is OPERATIONAL.",
        "broken_tool": lambda _a: (_ for _ in ()).throw(
            RuntimeError("503 upstream timeout")
        ),
    }

    print(f"=== AI06 Activity 1: Minimal ReAct Loop [{mode}] ===")
    ans, trace = run_minimal_react_loop(
        client, "Check if the vpn service is up.", tools_spec, registry
    )
    for step in trace:
        print(
            f"  Step {step.step} | Thought={step.thought} | "
            f"Action={step.action} | Obs={step.observation}"
        )
    print(f"  Final Answer: {ans}")

    print(f"\n=== AI06 Activity 1B: Tool Error Handling [{mode}] ===")
    err_ans, _ = run_minimal_react_loop(
        client, "Call broken_tool for vpn.", tools_spec, registry
    )
    print(f"  Handled Error Answer: {err_ans}")

    print(f"\n=== AI06 Activity 2: Typed StateGraph Runner [{mode}] ===")
    g_state = run_state_graph_agent(
        client, "Check vpn service status via graph.", tools_spec, registry
    )
    print(f"  Graph Trace: {g_state.trace}")
    print(f"  Final Answer: {g_state.final_answer}")

    print(f"\n=== AI06 Activity 3: Router + Parallel asyncio.gather [{mode}] ===")
    results = asyncio.run(
        run_parallel_handlers(
            client,
            [
                "My invoice shows double GST charges.",
                "My VPN keeps disconnecting every 5 minutes.",
            ],
        )
    )
    for decision, reply in results:
        print(f"  Route={decision.category} ({decision.reason}) -> {reply}")


if __name__ == "__main__":
    main()
