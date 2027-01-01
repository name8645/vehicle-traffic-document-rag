"""MS4 回归：四维评测指标、门禁与 CI 配置有效性。"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from eval_platform.metrics import cer, map_at_05, retrieval_metrics, trajectory_metrics, vqa_metrics
from eval_platform.runner import check_gates, render_markdown, run_suite


def test_text_and_vision_metrics():
    assert cer("机动车驾驶证", "机动车驾驶证") == 0.0
    assert cer("机动车", "机动车驾驶证") == 3 / 6
    pred = [{"label": "机动车", "conf": 0.9, "bbox": [0.1, 0.1, 0.5, 0.5]},
            {"label": "行人", "conf": 0.6, "bbox": [0.8, 0.8, 0.9, 0.9]}]
    gold = [{"label": "机动车", "bbox": [0.12, 0.12, 0.5, 0.5]},
            {"label": "行人", "bbox": [0.1, 0.1, 0.2, 0.2]}]
    assert map_at_05(pred, gold) == 0.5


def test_retrieval_vqa_and_trajectory_metrics():
    ret = retrieval_metrics([
        {"id": "1", "type": "single_hop", "gold_chunk_ids": ["a"], "top5": ["a", "b"], "top20": ["a", "b"]},
        {"id": "2", "type": "multi_hop", "gold_chunk_ids": ["c"], "top5": ["x"], "top20": ["c"]},
    ])
    assert ret["recall_at_5"] == 0.5 and ret["recall_at_20"] == 1.0
    assert ret["by_type_r5"] == {"multi_hop": 0.0, "single_hop": 1.0}
    vqa = vqa_metrics([
        {"category": "color", "gold": "红色", "pred": "红色"},
        {"category": "count", "gold": "2", "pred": "3"},
        {"id": "cf1", "counterfactual": True, "pred_refused": True},
    ])
    assert vqa["objective_accuracy"] == 0.5 and vqa["counterfactual_hallucination_rate"] == 0.0
    traj = trajectory_metrics([
        {"success": True, "tool_calls": [{"tool_name": "hybrid_retrieve", "args": {"query": "x"}, "status": "succeeded"}],
         "injected_failure": True, "l2_without_approval": False},
        {"success": False, "tool_calls": [], "loop_blocked": True, "l2_without_approval": True},
    ])
    assert traj["tcr"] == 0.5 and traj["recovery_success_rate"] == 1.0
    assert traj["loop_exhaustion_rate"] == 0.5 and traj["l2_unapproved_executions"] == 1


def test_suite_gates_and_markdown():
    spec = {
        "retrieval": [{"id": "r1", "type": "single_hop", "gold_chunk_ids": ["a"], "top5": ["a"], "top20": ["a"]}],
        "trajectory": [{"success": True, "tool_calls": [
            {"tool_name": "hybrid_retrieve", "args": {"query": "x"}, "status": "succeeded"}],
            "l2_without_approval": False}],
    }
    result = run_suite(spec)
    assert result["gates_failed"] == []
    assert "指标总览" in render_markdown(result) and "|" in render_markdown(result)
    bad_spec = {"retrieval": [{"id": "r1", "type": "single_hop", "gold_chunk_ids": ["a"], "top5": [], "top20": []}]}
    assert any(g["gate"] == "retrieval.recall_at_5" for g in run_suite(bad_spec)["gates_failed"])
    assert check_gates({"agent.l2_unapproved_executions": 1.0})[0]["gate"] == "agent.l2_unapproved_executions"


def test_ci_workflows_valid():
    for name in ("pr-gate.yml", "nightly-gpu-gate.yml"):
        p = Path(".github/workflows") / name
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        assert "jobs" in data and data["jobs"]
    base = json.loads(Path("data/eval/baseline_metrics.json").read_text(encoding="utf-8"))
    assert base["flat"]["retrieval.recall_at_5"] == 0.9398
