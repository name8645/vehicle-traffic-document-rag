"""Agent 工具注册中心与 14+ 核心工具（计划书 M5.2）。"""
from app.agent.tools.registry import (
    ApprovalRequired,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    canonical_args_hash,
    get_registry,
)

from app.retrieval.hybrid import HybridRetriever

from app.agent.tools.legacy import (
    MAX_TOOL_CONTEXT_CHARS,
    TOOLS,
    TOOLS_BY_NAME,
    _run_retrieve,
    compact_tool_json,
    compare_articles,
    hybrid_retrieve,
    run_tool_for_graph,
)

__all__ = [
    "ApprovalRequired", "ToolRegistry", "ToolResult", "ToolSpec", "canonical_args_hash", "get_registry",
    "MAX_TOOL_CONTEXT_CHARS", "TOOLS", "TOOLS_BY_NAME", "_run_retrieve", "compact_tool_json",
    "compare_articles", "hybrid_retrieve", "run_tool_for_graph", "HybridRetriever",
]
