"""LangGraph 可选 Agent 编排包（依赖 requirements-agent.txt，按需安装）。"""
from app.agent.graph import MAX_TOOL_ROUNDS, build_graph

__all__ = ["build_graph", "MAX_TOOL_ROUNDS"]
