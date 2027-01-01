"""Planner-Executor-Verifier 编排器（计划书 M5.1，LangGraph 状态模型落地版）。

状态流转：context_prepare → task_classify_and_plan → execute_step ⇄ verify →
  (await_approval 中断等待人工令牌 | reflect_and_replan ≤2 | generate_final)。
所有运行经 SQLite Checkpointer 落库，支持跨进程断点恢复与轨迹回放。
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Callable

from app.agent.checkpoint import AgentRun, load_run, save_run
from app.agent.executor import StepRecord, execute_plan
from app.agent.memory import get_session_store, resolve_standalone_query
from app.agent.planner import Plan, PlanStep, build_default_plan, validate_plan
from app.agent.tools.registry import ToolResult, get_registry
from app.agent.verifier import MAX_REPLANS, verify_plan_execution
from app.evidence.models import EvidenceRef
from app.evidence.store import get_evidence
from app.generation.llm import LLMClient


class PEVOrchestrator:
    def __init__(
        self,
        registry=None,
        llm_factory: Callable[[], Any] | None = None,
        planner_fn: Callable[[str, list[str]], Plan | None] | None = None,
    ) -> None:
        self.registry = registry or get_registry()
        self.llm_factory = llm_factory or LLMClient
        self.planner_fn = planner_fn

    def _emit(self, run: AgentRun, event: str, data: dict[str, Any]) -> None:
        run.events.append({"event": event, "data": data})

    def _context(self, run: AgentRun, query: str, approvals: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "run_id": run.run_id, "trace_id": run.trace_id or run.run_id,
            "owner_id": run.owner_id, "session_id": run.session_id,
            "tool_result_cache": run.tool_result_cache,
            "call_hash_counts": run.call_hash_counts,
            "approvals": approvals or {},
            "approval_token": run.approval_token,
            "query": query,
        }

    def _build_plan(self, query: str, attachment_ids: list[str], ctx: dict[str, Any]) -> Plan:
        if self.planner_fn:
            try:
                plan = self.planner_fn(query, attachment_ids)
                if plan is not None:
                    return validate_plan(plan)
            except Exception:
                pass  # 解析失败回退安全默认计划（计划书风险对策）
        from app.attachment_store import _load_info

        cats = {}
        for aid in attachment_ids:
            info = _load_info(aid)
            if info:
                cats[aid] = info.category
        return validate_plan(build_default_plan(query, attachment_ids, cats))

    def _collect_context_and_refs(self, run: AgentRun, records: list[dict[str, Any]]) -> tuple[str, list[str], list[EvidenceRef]]:
        parts: list[str] = []
        ids: list[str] = []
        refs: list[EvidenceRef] = []
        for rec in records:
            result = rec.get("result")
            if not result:
                continue
            ev_ids = result.get("evidence_ids") or []
            ids.extend(ev_ids)
            data = result.get("data") or {}
            if isinstance(data, dict):
                parts.append(f"[{rec['step_id']}] {rec['title']}：{str(data)[:1800]}")
                for i, eid in enumerate(ev_ids):
                    item = get_evidence(eid)
                    if item and item.text:
                        refs.append(EvidenceRef(citation_index=len(refs) + 1, evidence_id=eid, claim=item.text[:160]))
        return "\n\n".join(parts), ids, refs

    def _generate_final(
        self, run: AgentRun, records: list[dict[str, Any]], on_delta: Callable[[str], None] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        evidence_ctx, ids, refs = self._collect_context_and_refs(run, records)
        verification = verify_plan_execution(
            Plan.model_validate(run.plan),
            [type("R", (), {**r, "result": ToolResult(**r["result"]) if r.get("result") else None})() for r in records],
            trace_id=run.trace_id, refs=refs,
        )
        prompt_ctx = f"用户问题：{run.standalone_query or run.query}\n\n已执行工具与证据：\n{evidence_ctx or '（无工具证据）'}"
        if verification.incomplete:
            prompt_ctx += "\n\n注意：部分步骤未完成，必须明确标注未完成项，不得编造补齐。"
        llm = self.llm_factory()
        answer, degraded, reason = "", False, ""
        t0 = time.perf_counter()
        try:
            if getattr(llm, "available", False):
                stream = getattr(llm, "stream", None)
                if stream and on_delta:
                    for chunk in stream(run.standalone_query or run.query, prompt_ctx):
                        if chunk:
                            answer += chunk
                            on_delta(chunk)
                            self._emit(run, "delta", {"text": chunk})
                else:
                    answer = llm.generate(run.standalone_query or run.query, prompt_ctx)
                    if on_delta and answer:
                        on_delta(answer)
                        self._emit(run, "delta", {"text": answer})
            else:
                degraded = True
                reason = "当前模型服务未配置，仅返回工具执行摘要（不编造答案）"
                answer = "已执行工具步骤，但当前未配置生成模型；以下为工具证据摘要，请人工核实：\n" + (evidence_ctx[:1200] or "（无证据）")
        except Exception as exc:
            degraded = True
            reason = f"生成模型调用失败（{type(exc).__name__}），已返回工具证据摘要"
            answer = "生成失败，仅展示已获取的工具证据：\n" + (evidence_ctx[:1200] or "（无证据）")
        self._emit(run, "references", {
            "evidence_ids": ids,
            "citations": [{"evidence_id": e.evidence_id, "text": e.text[:300], "page": e.page,
                           "bbox": e.bbox.as_list() if e.bbox else None,
                           "time_span": e.time_span.label if e.time_span else ""}
                          for e in (get_evidence(i) for i in ids) if e],
            "verification": verification.model_dump(mode="json"),
        })
        metrics = {
            "llm_calls": 1 if not degraded else 0,
            "step_count": len(records),
            "evidence_count": len(ids),
            "generation_ms": round((time.perf_counter() - t0) * 1000, 1),
            "verification_ok": verification.ok,
            "degraded": degraded,
            "degraded_reason": reason,
            "incomplete": verification.incomplete,
        }
        return answer, metrics

    def _finish(self, run: AgentRun, answer: str, metrics: dict[str, Any], status: str = "completed") -> AgentRun:
        run.answer = answer
        run.status = status
        run.metrics.update(metrics)
        self._emit(run, "done", {"status": status, "answer_chars": len(answer), "metrics": run.metrics})
        save_run(run)
        store = get_session_store()
        if run.session_id and store.get_session(run.session_id, run.owner_id):
            store.append_message(run.session_id, "user", run.query, owner_id=run.owner_id)
            store.append_message(run.session_id, "assistant", answer, run_id=run.run_id, owner_id=run.owner_id)
        return run

    def start(
        self,
        query: str,
        owner_id: str = "default",
        session_id: str | None = None,
        attachment_ids: list[str] | None = None,
        trace_id: str = "",
        on_delta: Callable[[str], None] | None = None,
    ) -> AgentRun:
        store = get_session_store()
        history = store.get_messages(session_id, owner_id) if session_id else []
        standalone, rewrite_used, reason = resolve_standalone_query(query, history)
        run = AgentRun(
            owner_id=owner_id, session_id=session_id, trace_id=trace_id or uuid.uuid4().hex[:12],
            query=query, standalone_query=standalone, status="running",
            metrics={"rewrite_used": rewrite_used, "rewrite_reason": reason},
        )
        plan = self._build_plan(standalone, list(attachment_ids or []), self._context(run, standalone))
        run.plan = plan.model_dump(mode="json")
        self._emit(run, "plan", {"plan_id": plan.plan_id, "template": plan.template,
                                 "steps": [s.model_dump(mode="json") for s in plan.steps]})
        save_run(run)
        return self._drive(run, Plan.model_validate(run.plan), on_delta)

    def _drive(self, run: AgentRun, plan: Plan, on_delta=None, approvals=None) -> AgentRun:
        ctx = self._context(run, run.standalone_query or run.query, approvals)
        run.tool_result_cache = dict(ctx.get("tool_result_cache") or {})
        run.call_hash_counts = dict(ctx.get("call_hash_counts") or {})
        records: list[StepRecord] = []
        from app.agent.executor import ExecutionReport

        def _on_step(rec: StepRecord):
            self._emit(run, "step_update", {
                "step_id": rec.step_id, "tool_name": rec.tool_name, "status": rec.status,
                "elapsed_ms": rec.elapsed_ms, "summary": rec.error or (rec.result.data if rec.result else ""),
            })

        report = execute_plan(plan, ctx, self.registry, on_step=_on_step)
        records = report.records
        run.step_results = [r.model_dump(mode="json") for r in records]
        run.tool_calls = [{"step_id": r.step_id, "tool_name": r.tool_name,
                           "args": next((s.args for s in plan.steps if s.step_id == r.step_id), {}),
                           "status": r.status} for r in records]
        run.evidence_ids = sorted({eid for r in records if r.result for eid in r.result.evidence_ids})
        run.metrics["tool_calls"] = len(records)

        if report.paused:
            run.status = "awaiting_approval"
            run.approval_token = uuid.uuid4().hex[:20]
            step = next(s for s in plan.steps if s.step_id == report.approval_step_id)
            self._emit(run, "approval_required", {
                "run_id": run.run_id, "step_id": step.step_id, "tool_name": step.tool_name,
                "args_preview": step.args, "risk_note": "", "approval_token": run.approval_token,
            })
            save_run(run)
            return run

        # 有限重规划：失败/证据不足时补充一次锚定检索，上限 max_replans=2
        ver = verify_plan_execution(plan, records, trace_id=run.trace_id)
        if ver.replan_needed and plan.replans < MAX_REPLANS:
            plan.replans += 1
            run.plan = plan.model_dump(mode="json")
            extra = PlanStep(step_id=f"replan_{plan.replans}", title="重规划：补充锚定检索",
                             tool_name="hybrid_retrieve", args={"query": run.standalone_query or run.query, "top_k": 5})
            plan.steps.append(extra)
            self._emit(run, "plan", {"plan_id": plan.plan_id, "template": "replan",
                                     "steps": [s.model_dump(mode="json") for s in plan.steps]})
            replan_report = execute_plan(Plan(goal=plan.goal, steps=[extra]), ctx, self.registry, on_step=_on_step)
            records.extend(replan_report.records)
            run.step_results = [r.model_dump(mode="json") for r in records]
            run.tool_calls.append({"step_id": extra.step_id, "tool_name": extra.tool_name, "args": extra.args,
                                   "status": replan_report.records[0].status})
            run.evidence_ids = sorted({eid for r in records if r.result for eid in r.result.evidence_ids})

        answer, metrics = self._generate_final(run, run.step_results, on_delta)
        return self._finish(run, answer, metrics)

    def approve(
        self,
        run_id: str,
        owner_id: str = "default",
        decision: str = "approve",
        approval_token: str = "",
        edited_args: dict[str, Any] | None = None,
        on_delta=None,
    ) -> AgentRun:
        run = load_run(run_id, owner_id)
        if run is None:
            raise KeyError("RUN_NOT_FOUND")
        if run.status != "awaiting_approval":
            raise ValueError("RUN_NOT_AWAITING_APPROVAL")
        if approval_token != run.approval_token or not approval_token:
            raise PermissionError("INVALID_APPROVAL_TOKEN")

        plan = Plan.model_validate(run.plan)
        if decision == "reject":
            for r in run.step_results:
                if r["status"] == "awaiting_approval":
                    r["status"] = "skipped"
                    r["error"] = "人工审批拒绝"
            answer, metrics = self._generate_final(run, run.step_results, on_delta)
            metrics["approval_decision"] = "rejected"
            return self._finish(run, answer, metrics)
        if decision != "approve":
            raise ValueError("INVALID_APPROVAL_DECISION")

        if edited_args:
            for r in run.step_results:
                if r["status"] == "awaiting_approval":
                    r["status"] = "pending"
            for s in plan.steps:
                if s.status == "awaiting_approval":
                    s.args = edited_args
                    s.status = "pending"
        run.status = "running"
        return self._drive(run, plan, on_delta, approvals={run.run_id: run.approval_token})
