"""MS3 回归：DAG 规划、工具网关、Verifier、HITL 审批与轨迹回放。"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent import pev_graph
from app.agent.checkpoint import AgentRun, load_run, save_run
from app.agent.executor import execute_plan
from app.agent.planner import Plan, PlanStep, build_default_plan, plan_from_json, topological_order, validate_plan
from app.agent.tools.registry import ApprovalRequired, ToolRegistry, ToolSpec, canonical_args_hash
from app.agent.verifier import verify_plan_execution
from app.api import runs as runs_api
from app.main import app


@pytest.fixture(autouse=True)
def _isolate_runtime(tmp_path: Path, monkeypatch):
    stub = type("S", (), {"runtime_dir": tmp_path, "project_root": tmp_path})()
    monkeypatch.setattr("app.agent.checkpoint.get_settings", lambda: stub)
    monkeypatch.setattr("app.agent.memory.get_settings", lambda: stub)
    monkeypatch.setattr("app.evidence.store.get_settings", lambda: stub)
    monkeypatch.setattr("app.config.get_settings", lambda: stub)
    return tmp_path


def test_registry_validation_loop_idempotency_and_l2(tmp_path: Path):
    calls = []
    reg = ToolRegistry()

    def _echo(args, ctx):
        calls.append(dict(args))
        return {"ok": True, "value": args.get("x")}

    reg.register(ToolSpec("echo", "回显", {"type": "object", "properties": {"x": {"type": "integer"}},
                                          "required": ["x"], "additionalProperties": False}, _echo))
    ctx = {"run_id": "r1"}
    assert reg.execute("echo", {"x": "not-int"}, ctx).error_code == "VALIDATION_ERROR"
    assert calls == []
    r1 = reg.execute("echo", {"x": 1}, ctx, step_id="s1")
    assert r1.status == "succeeded"
    reg.execute("echo", {"x": 1}, ctx, step_id="s1")  # 幂等缓存，不再执行函数体
    assert len(calls) == 1
    reg.execute("echo", {"x": 2}, ctx)
    reg.execute("echo", {"x": 2}, ctx)
    r_loop = reg.execute("echo", {"x": 2}, ctx)
    assert r_loop.status == "loop_blocked" and r_loop.error_code == "LOOP_DETECTED"
    assert canonical_args_hash("echo", {"x": 1}) == canonical_args_hash("echo", {"x": 1})

    reg.register(ToolSpec("write_file", "受控写", {"type": "object", "properties": {"name": {"type": "string"}}},
                          lambda a, c: (tmp_path / a["name"]).write_text("ok", encoding="utf-8") or {"written": True},
                          permission_level="L2", risk_note="将写文件"))
    with pytest.raises(ApprovalRequired):
        reg.execute("write_file", {"name": "a.txt"}, {"run_id": "r2", "approval_token": "tok"}, step_id="s9")
    assert not (tmp_path / "a.txt").exists()
    ok = reg.execute("write_file", {"name": "a.txt"},
                     {"run_id": "r2", "approval_token": "tok", "approvals": {"r2": "tok"}}, step_id="s9")
    assert ok.status == "succeeded" and (tmp_path / "a.txt").read_text(encoding="utf-8") == "ok"
    assert len(reg.openai_tools()) == 2


def test_planner_dag_and_templates():
    fast = build_default_plan("机动车驾驶证有效期分为哪几种？")
    assert fast.template == "fast_path" and len(fast.steps) == 1
    cmp = build_default_plan("北京和上海闯红灯处罚有什么区别？")
    assert cmp.template == "comparison_matrix" and cmp.steps[1].depends_on == ["s1"]
    review = build_default_plan("这张图是否违法？", ["aid1"], {"aid1": "image"})
    assert review.template == "evidence_review"
    video = build_default_plan("碰撞前发生了什么？", ["aid1"], {"aid1": "video"})
    assert video.template == "video_timeline" and len(video.steps) == 2

    parsed = plan_from_json('```json\n{"goal":"g","steps":[{"step_id":"s1","title":"检索","tool_name":"hybrid_retrieve","args":{"query":"x"}}]}\n```', "g")
    assert parsed.steps[0].tool_name == "hybrid_retrieve"
    with pytest.raises(ValueError, match="环"):
        topological_order([PlanStep(step_id="a", title="a", tool_name="hybrid_retrieve", depends_on=["b"]),
                           PlanStep(step_id="b", title="b", tool_name="hybrid_retrieve", depends_on=["a"])])
    with pytest.raises(ValueError, match="超过上限"):
        validate_plan(Plan(goal="x", steps=[PlanStep(step_id=f"s{i}", title=f"s{i}", tool_name="hybrid_retrieve")
                                           for i in range(13)]))


def test_compute_tools_deterministic():
    from app.agent.tools.compute_tools import penalty_and_deadline_calc, score_calculator

    assert score_calculator({"rule_items": [{"violation": "闯红灯", "score": 6}, {"violation": "逆行", "score": 3}]}, {})["total_score"] == 9
    assert score_calculator({"rule_items": [{"score": 6}, {"score": 6}]}, {})["reaches_12_threshold"] is True
    with pytest.raises(ValueError):
        score_calculator({"rule_items": [{"score": 99}]}, {})
    out = penalty_and_deadline_calc({"start_date": "2027-01-01", "deadline_days": 3, "fine_min": 200, "fine_max": 500}, {})
    assert out["due_date"] == "2027-01-04" and out["fine_range"] == {"min_cny": 200, "max_cny": 500}


def test_executor_and_verifier():
    reg = ToolRegistry()
    order = []

    def _ret(args, ctx):
        order.append(args["tag"])
        return {"tag": args["tag"]}

    reg.register(ToolSpec("t", "t", {"type": "object", "properties": {"tag": {"type": "string"}}, "required": ["tag"]}, _ret))
    plan = Plan(goal="dag", steps=[
        PlanStep(step_id="s2", title="后", tool_name="t", args={"tag": "b"}, depends_on=["s1"]),
        PlanStep(step_id="s1", title="先", tool_name="t", args={"tag": "a"}),
    ])
    rep = execute_plan(plan, {"run_id": "r"}, registry=reg)
    assert order == ["a", "b"] and all(r.status == "succeeded" for r in rep.records)
    ver = verify_plan_execution(plan, rep.records, trace_id="r")
    assert ver.ok is True and ver.replan_needed is False
    bad = verify_plan_execution(plan, rep.records, trace_id="r", answer="依据[9]")
    assert bad.ok is False and "越界引用" in "".join(bad.reasons)


class _FakeLLM:
    available = True

    def generate(self, query, context):
        return "已完成检索并依据证据作答 [1]。"

    def stream(self, query, context):
        yield "已完成检索"
        yield "并依据证据作答 [1]。"


def test_pev_hitl_approval_and_trace_api(monkeypatch):
    reg = ToolRegistry()

    def _retrieve(args, ctx):
        from app.evidence.models import EvidenceItem
        from app.evidence.store import put_evidence

        put_evidence(EvidenceItem(evidence_id="ev_demo_1", source_type="kb_pdf",
                                  trace_id=str(ctx.get("trace_id") or ctx.get("run_id")), text="闯红灯记6分"))
        return {"hits": [{"text": "闯红灯记6分"}], "evidence_ids": ["ev_demo_1"]}

    reg.register(ToolSpec("hybrid_retrieve", "检索", {"type": "object", "properties": {"query": {"type": "string"}}}, _retrieve))
    reg.register(ToolSpec("export_report", "导出", {"type": "object", "properties": {"content": {"type": "string"}}},
                          lambda a, c: {"path": "data/exports/report.md"}, permission_level="L2", risk_note="写文件"))

    def _plan(query, aids):
        return Plan(goal=query, template="approval_demo", complexity="complex", steps=[
            PlanStep(step_id="s1", title="检索", tool_name="hybrid_retrieve", args={"query": query}),
            PlanStep(step_id="s2", title="导出报告", tool_name="export_report", args={"content": "报告"}, depends_on=["s1"]),
        ])

    monkeypatch.setattr(runs_api, "_orchestrator", lambda: pev_graph.PEVOrchestrator(
        registry=reg, llm_factory=lambda: _FakeLLM(), planner_fn=_plan))
    client = TestClient(app)
    r = client.post("/api/v1/runs", json={"query": "闯红灯记几分？"}, headers={"X-Owner-Id": "u1"})
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "awaiting_approval" and d["approval_token"]
    assert not (Path("data/exports/report.md")).exists()
    assert [e["event"] for e in d["events"][:2]] == ["plan", "step_update"]

    deny = client.post(f"/api/v1/runs/{d['run_id']}/approve",
                       json={"decision": "approve", "approval_token": "wrong"}, headers={"X-Owner-Id": "u1"})
    assert deny.status_code == 403 and deny.json()["detail"]["code"] == "INVALID_APPROVAL_TOKEN"
    assert client.get(f"/api/v1/runs/{d['run_id']}", headers={"X-Owner-Id": "u2"}).status_code == 404

    done = client.post(f"/api/v1/runs/{d['run_id']}/approve",
                       json={"decision": "approve", "approval_token": d["approval_token"]}, headers={"X-Owner-Id": "u1"})
    assert done.status_code == 200
    assert done.json()["status"] == "completed" and done.json()["metrics"]["verification_ok"] is True
    assert done.json()["answer"]
    trace = client.get(f"/api/v1/runs/{d['run_id']}/trace", headers={"X-Owner-Id": "u1"}).json()
    assert trace["status"] == "completed" and len(trace["tool_calls"]) == 2
    assert any(e["event"] == "approval_required" for e in trace["events"])
