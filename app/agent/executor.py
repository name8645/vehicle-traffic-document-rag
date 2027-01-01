"""Executor：按 DAG 依赖调度工具，统一预算、幂等与失败记录。"""
from __future__ import annotations

import time
from typing import Any, Callable

from pydantic import BaseModel, Field

from app.agent.planner import Plan, topological_order
from app.agent.tools.registry import ToolRegistry, ToolResult, get_registry


class StepRecord(BaseModel):
    step_id: str
    title: str
    tool_name: str
    status: str
    result: ToolResult | None = None
    elapsed_ms: float = 0.0
    error: str = ""


class ExecutionReport(BaseModel):
    records: list[StepRecord] = Field(default_factory=list)
    paused: bool = False
    approval_step_id: str = ""
    budget_exhausted: bool = False
    elapsed_ms: float = 0.0


ExecutionReport.model_rebuild()


def execute_plan(
    plan: Plan,
    ctx: dict[str, Any],
    registry: ToolRegistry | None = None,
    on_step: Callable[[StepRecord], None] | None = None,
    max_wall_s: float = 120.0,
) -> ExecutionReport:
    """拓扑调度所有步骤；遇到 L2 ApprovalRequired 时暂停执行并返回审批点。"""
    reg = registry or get_registry()
    order = topological_order(plan.steps)
    by_id = {s.step_id: s for s in plan.steps}
    done: set[str] = set()
    report = ExecutionReport()
    t0 = time.perf_counter()

    for sid in order:
        if time.perf_counter() - t0 > max_wall_s:
            report.budget_exhausted = True
            break
        step: PlanStep = by_id[sid]
        if any(dep in report.records and report.records[[r.step_id for r in report.records].index(dep)].status != "succeeded"
               for dep in step.depends_on):
            step.status = "skipped"
            step.error = "上游步骤失败，已跳过"
            rec = StepRecord(step_id=sid, title=step.title, tool_name=step.tool_name, status="skipped", error=step.error)
            report.records.append(rec)
            if on_step:
                on_step(rec)
            continue
        step.status = "running"
        ts = time.perf_counter()
        try:
            result = reg.execute(step.tool_name, step.args, ctx, step_id=sid)
            step.status = "succeeded" if result.status == "succeeded" else "failed"
            rec = StepRecord(step_id=sid, title=step.title, tool_name=step.tool_name,
                             status=step.status, result=result,
                             elapsed_ms=round((time.perf_counter() - ts) * 1000, 1),
                             error=result.error_message)
        except Exception as exc:
            from app.agent.tools.registry import ApprovalRequired

            if isinstance(exc, ApprovalRequired):
                step.status = "awaiting_approval"
                report.paused = True
                report.approval_step_id = sid
                rec = StepRecord(step_id=sid, title=step.title, tool_name=step.tool_name,
                                 status="awaiting_approval", error=str(exc))
                report.records.append(rec)
                if on_step:
                    on_step(rec)
                break
            step.status = "failed"
            step.error = f"{type(exc).__name__}: {exc}"
            rec = StepRecord(step_id=sid, title=step.title, tool_name=step.tool_name,
                             status="failed", elapsed_ms=round((time.perf_counter() - ts) * 1000, 1),
                             error=step.error)
        report.records.append(rec)
        if on_step:
            on_step(rec)
        done.add(sid)
    report.elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return report
