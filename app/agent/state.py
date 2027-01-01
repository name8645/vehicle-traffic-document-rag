"""LangGraph Agent 图内共享状态定义。"""
from __future__ import annotations

from typing import Any, TypedDict

from app.schemas import Citation, RetrievalTrace, RetrievedHit


class AgentState(TypedDict, total=False):
    # 输入（来自 ChatRequest）
    query: str
    mode: str                    # json / stream
    config: str                  # A / B / C / D
    top_k: int
    city: str | None
    use_rewrite: bool
    attachment_ids: list[str]
    owner_id: str
    trace_id: str

    # 图内流转
    messages: list[Any]          # BaseMessage 列表，承载 tool_calls 与 ToolMessage
    tool_calls: list[dict[str, Any]]
    steps: list[str]
    tool_round: int
    chosen_tool: str
    needs_continue: bool
    traces: list[RetrievalTrace]
    attachment_hits: list[RetrievedHit]
    trace: RetrievalTrace | None
    hits: list[RetrievedHit]
    citations: list[Citation]
    context: str
    decision: Any                # RefusalDecision
    answer: str
    hit: bool
    refused: bool
    degraded: bool
    degraded_reason: str
    judge_verdict: str
    llm_provider: str
    llm_model: str
    generation_source: str
    latency_ms: float
