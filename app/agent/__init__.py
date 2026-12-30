"""LangGraph 可选 Agent 编排包（依赖 requirements-agent.txt，按需安装）。"""
from __future__ import annotations

from typing import Any

import app.agent as _pkg
from app.agent.graph import MAX_TOOL_ROUNDS, build_graph

_COMPILED: Any | None = None
_COMPILED_FACTORY: Any | None = None


def get_compiled_graph() -> Any:
    """编译图单例缓存：避免每次请求重编译；工厂函数被替换（如单测注入）时自动失效。"""
    global _COMPILED, _COMPILED_FACTORY
    factory = _pkg.build_graph
    if _COMPILED is None or _COMPILED_FACTORY is not factory:
        _COMPILED = factory().compile()
        _COMPILED_FACTORY = factory
    return _COMPILED


__all__ = ["build_graph", "get_compiled_graph", "MAX_TOOL_ROUNDS"]
