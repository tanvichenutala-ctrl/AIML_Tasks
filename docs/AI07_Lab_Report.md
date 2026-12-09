# AI07 Lab Report — MCP, Memory & Multi-Agent Systems

## 1. MCP Server & Client (`src/ai_lab/ai07_mcp_server.py`)
- **Protocol:** JSON-RPC 2.0 MCP server (`stdio` + in-process `MCPClientSession`) exposing:
  - **Tools (3):** `search_kb` (Day 13 Hybrid BM25+Vector RRF), `get_ticket` (read-only), `create_ticket` (write with `approved=True` requirement).
  - **Resource (1):** `policy://catalog` returning the indexed policy filenames and chunk count.
- **Security Controls:**
  - Auth token enforcement (`MCP_AUTH_TOKEN`, rejecting missing/wrong tokens with JSON-RPC `-32001`).
  - Strict Pydantic v2 input validation (`SearchKBInput`, `CheckTicketInput`, `MCPCreateTicketInput`).
  - Least privilege: read tools (`search_kb`, `get_ticket`) execute directly; write tool (`create_ticket`) blocks when `approved=False`.

## 2. Agent Memory (`src/ai_lab/ai07_memory_multiagent.py`)
- **Short-Term Memory + Compaction (`ConversationMemory`):** Retains the most recent `N` turns and compacts older turns into `summary_facts` whenever turn count or token budget is exceeded, preserving key entities (`EMP-402`, `macOS`).
- **Long-Term Memory (`LongTermMemoryStore`):** Persists facts in SQLite with embeddings and retrieves relevant facts by cosine similarity.

## 3. Multi-Agent Trade-Offs & Supervisor Routing
- **Design Comparison (Single Agent vs. Multi-Agent):**
  - **Support Triage Bot -> Single Agent (or Fixed Router):** Low step count and shared context; adding a supervisor + multiple agents increases latency, token cost, and coordination errors unnecessarily.
  - **Research Report Writer -> Multi-Agent (Orchestrator + Specialist Workers):** Splitting search/research from synthesis/verification keeps each agent's context clean and parallelizable, justifying the extra orchestration cost.
- **Supervisor Pattern (`SupervisorOrchestrator`):** Routes 3 test prompts cleanly between `math` (`60 * 5 + 500 -> 800`, `(14 + 6) * 3 -> 60`) and `researcher` (`home office stipend -> hr_expense_policy#1`).
