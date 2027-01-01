"""统一工具网关：Schema 强校验、三级权限、Loop 熔断、幂等缓存、统一 ToolResult。

L0/L1 自动执行；L2 受控写必须持有效审批令牌（HITL Compliance 一票否决）。
基础设施故障（AppError）不上吞，业务工具异常转结构化 failed 结果。
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import jsonschema
from pydantic import BaseModel, Field

from app.errors import AppError


class ApprovalRequired(Exception):
    def __init__(self, run_id: str, step_id: str, tool_name: str, args: dict[str, Any], risk_note: str = "") -> None:
        self.run_id, self.step_id, self.tool_name, self.args, self.risk_note = run_id, step_id, tool_name, args, risk_note
        super().__init__(f"工具 {tool_name} 属于 L2 受控写，必须经人工审批后执行")


@dataclass
class ToolSpec:
    name: str
    description: str
    args_schema: dict[str, Any]
    handler: Callable[[dict[str, Any], dict[str, Any]], Any]
    permission_level: str = "L0"  # L0 / L1 / L2
    timeout_s: float = 15.0
    max_retries: int = 1
    estimated_cost_s: float = 1.0
    idempotent: bool = True
    risk_note: str = ""


class ToolResult(BaseModel):
    status: str  # succeeded / failed / validation_error / loop_blocked
    data: Any = None
    evidence_ids: list[str] = Field(default_factory=list)
    error_code: str = ""
    error_message: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)

    def __init__(self, status: str = "succeeded", **data: Any) -> None:
        super().__init__(status=status, **data)


def canonical_args_hash(tool_name: str, args: dict[str, Any]) -> str:
    raw = json.dumps({"tool": tool_name, "args": args}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._lock = threading.RLock()

    def register(self, spec: ToolSpec) -> None:
        with self._lock:
            self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return sorted(self._specs)

    def openai_tools(self, levels: tuple[str, ...] = ("L0", "L1", "L2")) -> list[dict[str, Any]]:
        return [
            {"type": "function", "function": {
                "name": s.name, "description": s.description, "parameters": s.args_schema,
            }}
            for s in self._specs.values() if s.permission_level in levels
        ]

    def execute(
        self,
        name: str,
        args: dict[str, Any],
        ctx: dict[str, Any] | None = None,
        step_id: str = "",
    ) -> ToolResult:
        ctx = ctx or {}
        spec = self._specs.get(name)
        if spec is None:
            return ToolResult("failed", error_code="UNKNOWN_TOOL", error_message=f"未注册工具：{name}")

        # 幂等：相同 run_id + step_id 直接返回持久化结果，避免恢复重复执行
        idempotency_key = f"{ctx.get('run_id', '')}:{step_id}"
        if step_id and idempotency_key in ctx.get("tool_result_cache", {}):
            cached = ctx["tool_result_cache"][idempotency_key]
            return ToolResult.model_validate(cached) if isinstance(cached, dict) else cached

        try:
            jsonschema.validate(instance=args or {}, schema=spec.args_schema)
        except jsonschema.ValidationError as exc:
            return ToolResult("validation_error", error_code="VALIDATION_ERROR",
                              error_message=f"参数校验失败：{exc.message}")

        # 死循环防护：同一 run 内完全相同调用 ≥3 次直接熔断
        digest = canonical_args_hash(name, args or {})
        history: dict[str, int] = ctx.setdefault("call_hash_counts", {})
        history[digest] = history.get(digest, 0) + 1
        if history[digest] >= 3:
            return ToolResult("loop_blocked", error_code="LOOP_DETECTED",
                              error_message=f"工具 {name} 相同参数重复调用达到 3 次，已熔断该分支",
                              metrics={"call_hash": digest, "repeat": history[digest]})

        if spec.permission_level == "L2":
            approvals: dict[str, str] = ctx.get("approvals") or {}
            token = approvals.get(f"{ctx.get('run_id', '')}:{step_id}") or approvals.get(ctx.get("run_id", ""))
            if token != ctx.get("approval_token"):
                raise ApprovalRequired(ctx.get("run_id", ""), step_id, name, args or {}, spec.risk_note)

        t0 = time.perf_counter()
        try:
            data = spec.handler(args or {}, ctx)
            result = ToolResult("succeeded", data=data, metrics={
                "tool": name, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                "call_hash": digest,
            })
            if isinstance(data, dict):
                result.evidence_ids = list(data.get("evidence_ids") or [])
        except (ApprovalRequired, AppError):
            raise
        except Exception as exc:
            result = ToolResult("failed", error_code=type(exc).__name__.upper(),
                                error_message=f"工具执行失败：{type(exc).__name__}: {exc}",
                                metrics={"tool": name, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)})
        if step_id:
            ctx.setdefault("tool_result_cache", {})[idempotency_key] = result.model_dump(mode="json")
        return result


_REGISTRY: ToolRegistry | None = None
_REG_LOCK = threading.Lock()


def get_registry() -> ToolRegistry:
    global _REGISTRY
    with _REG_LOCK:
        if _REGISTRY is None:
            from app.agent.tools.catalog import register_all_tools

            _REGISTRY = ToolRegistry()
            register_all_tools(_REGISTRY)
        return _REGISTRY
