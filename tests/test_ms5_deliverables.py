# -*- coding: utf-8 -*-
"""MS5 交付物回归测试：数据集校验、模型清单校验、指标可复算、文档与脚本存在性、原始 JSON 可溯源。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_vision_benchmarks_validate_and_have_no_leak():
    mod = _load_script("validate_datasets")
    result = mod.validate()
    assert result["passed"], result["errors"]
    stats = result["stats"]
    assert stats["text_layout"] >= 20
    assert stats["traffic_det"] >= 40
    assert stats["traffic_det_subsets"]["night"] >= 5
    assert stats["traffic_det_subsets"]["occluded"] >= 5
    assert stats["vqa_auto"] >= 40 and stats["vqa_counterfactual"] >= 10
    assert stats["video_event"] >= 30
    assert stats["agent_tasks"] >= 180
    assert stats["unique_visual_assets"] == stats["text_layout"] + stats["traffic_det"] + stats["vqa_auto"] + stats["video_event"]


def test_agent_task_set_gold_is_traceable_to_eval_set():
    tasks = json.loads((ROOT / "data" / "eval" / "benchmarks" / "agent_task_set.json").read_text(encoding="utf-8"))["tasks"]
    eval_set = json.loads((ROOT / "data" / "eval" / "eval_set.json").read_text(encoding="utf-8"))
    eval_chunks = {c for x in eval_set for c in (x.get("gold_chunk_ids") or [])}
    eval_questions = {x["question"] for x in eval_set}
    for t in tasks:
        for cid in t["gold_chunk_ids"]:
            assert cid in eval_chunks, (t["id"], cid)
        if t["category"] == "approval":
            assert t["must_approve"] is True
        if t["gold_source"] == "eval_set":
            assert any(t["query"].startswith(q.rstrip("？?")) for q in eval_questions), t["id"]


def test_model_manifest_checks_sha_and_mismatch(tmp_path: Path, monkeypatch):
    mod = _load_script("download_models_v2")
    local = tmp_path / "models" / "demo"
    local.mkdir(parents=True)
    f = local / "weights.bin"
    f.write_bytes(b"abc123")
    good = mod.sha256_file(f)
    asset = {"name": "demo", "role": "t", "license": "t", "required": True, "local_dir": "models/demo",
             "source": {"type": "local"}, "files": ["weights.bin"], "sha256": {"weights.bin": good}}
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    row = mod.check_asset(asset)
    assert row["status"] == "ok" and not row["mismatched"]
    f.write_bytes(b"tampered")
    row2 = mod.check_asset(asset)
    assert row2["status"] == "partial" and row2["mismatched"][0]["file"] == "weights.bin"


def test_committed_model_manifest_has_required_hashes():
    manifest = json.loads((ROOT / "data" / "models_manifest_v2.json").read_text(encoding="utf-8"))
    by_name = {a["name"]: a for a in manifest["assets"]}
    for name in ("bge-small-zh-v1.5", "bge-reranker-base"):
        assert by_name[name]["sha256"].get("model.safetensors"), name


def test_platform_report_metrics_are_recomputable_from_source():
    from eval_platform.metrics import retrieval_metrics

    spec = json.loads((ROOT / "data" / "eval" / "platform_input.json").read_text(encoding="utf-8"))
    report = json.loads((ROOT / "data" / "eval" / "platform_report.json").read_text(encoding="utf-8"))
    recomputed = retrieval_metrics(spec["retrieval"])
    for key in ("recall_at_5", "recall_at_20"):
        assert report["metrics"]["retrieval"][key] == recomputed[key]


def test_ms5_deliverable_docs_and_assets_exist():
    required = [
        "README.md", "MODEL_CARD.md",
        "docs/架构设计说明书_v2.md", "docs/Agent工具与权限规范.md",
        "docs/视觉评测数据集卡.md", "docs/显存调度与运维手册.md",
        "docs/测试与消融总报告.md", "docs/求职作品集_项目亮点与指标速查.md",
        "docs/面试自测20问.md",
        "data/eval/dataset_validation.json", "data/eval/models_status_report.json",
        "data/eval/demo_scenarios_report.json", "data/eval/demo_scenarios_report.md",
        "data/eval/security_eval_report.json", "data/eval/chaos_drill_report.json",
        "data/eval/platform_report.json",
        "scripts/run_demo_scenarios.py", "scripts/start_traffic_vision.py",
        "scripts/build_vision_benchmarks.py", "scripts/validate_datasets.py",
        "scripts/download_models_v2.py",
    ]
    missing = [p for p in required if not (ROOT / p).exists()]
    assert not missing, missing


def test_resume_metrics_in_portfolio_are_traceable():
    """作品集里引用的关键数字必须能在原始报告中找到（防止文档与数据漂移）。"""
    portfolio = (ROOT / "docs" / "求职作品集_项目亮点与指标速查.md").read_text(encoding="utf-8")
    retrieval = json.loads((ROOT / "data" / "eval" / "local_retrieval_recheck.json").read_text(encoding="utf-8"))["results"]
    platform = json.loads((ROOT / "data" / "eval" / "platform_report.json").read_text(encoding="utf-8"))
    security = json.loads((ROOT / "data" / "eval" / "security_eval_report.json").read_text(encoding="utf-8"))
    demo = json.loads((ROOT / "data" / "eval" / "demo_scenarios_report.json").read_text(encoding="utf-8"))
    assert f"{retrieval['C']['recall_at_5']:.4f}" in portfolio
    assert f"{retrieval['C']['recall_at_20']:.4f}" in portfolio
    assert f"{platform['metrics']['retrieval']['recall_at_5']:.4f}" in portfolio
    assert f"{security['passed']}/{security['total']}" in portfolio
    assert f"{len(demo['rounds'])}/{len(demo['rounds'])}" in portfolio
    assert all(c["ok"] for r in demo["rounds"] for c in r["cases"])
