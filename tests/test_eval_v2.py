# -*- coding: utf-8 -*-
"""评测集 v2（100 条，含 25 条短口语子集）与评测器子集指标测试。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.evaluator import _build_subsets, evaluate
from app.schemas import EvalMetrics, EvalReport

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"


def _load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval_mod_v2", ROOT / "scripts" / "run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not CHUNKS_PATH.exists(), reason="需要本机 data/processed/chunks.jsonl 做锚点核对")
def test_eval_set_v2_integrity():
    v1 = json.loads((ROOT / "data" / "eval" / "eval_set_v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((ROOT / "data" / "eval" / "eval_set.json").read_text(encoding="utf-8"))
    assert len(v1) == 75 and len(v2) == 100
    assert v2[:75] == v1, "v1 75 条必须原样保留"
    col = v2[75:]
    assert len(col) == 25 and all(i["type"] == "colloquial" and i.get("colloquial") for i in col)
    probes = [i for i in col if i["colloquial_group"] == "probe10"]
    news = [i for i in col if i["colloquial_group"] == "new15"]
    assert len(probes) == 10 and len(news) == 15
    assert [p["question"] for p in probes] == [
        "闯红灯扣几分", "车子年检去哪办", "不戴头盔罚多少钱", "号牌丢了怎么补办", "换驾驶证要啥材料",
        "摩托车不戴头盔扣几分", "实习期多长时间", "酒驾扣几分", "车卖掉过户要什么材料", "驾照期满换证去哪办",
    ]
    chunk_ids = {json.loads(line)["chunk_id"] for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()}
    for item in v2:
        assert all(cid in chunk_ids for cid in item["gold_chunk_ids"])
        assert bool(item["gold_chunk_ids"]) == (not item["should_refuse"])


def test_build_subsets_math():
    records = [
        {"id": "a", "colloquial": False, "colloquial_group": "", "should_refuse": False, "refused_pred": False, "r5": 1.0, "r20": 1.0},
        {"id": "b", "colloquial": False, "colloquial_group": "", "should_refuse": False, "refused_pred": True, "r5": 1.0, "r20": 1.0},
        {"id": "r1", "colloquial": False, "colloquial_group": "", "should_refuse": True, "refused_pred": True, "r5": None, "r20": None},
        {"id": "c1", "colloquial": True, "colloquial_group": "probe10", "should_refuse": False, "refused_pred": True, "r5": 0.0, "r20": 1.0},
        {"id": "n1", "colloquial": True, "colloquial_group": "new15", "should_refuse": False, "refused_pred": False, "r5": 1.0, "r20": 1.0},
        {"id": "n2", "colloquial": True, "colloquial_group": "new15", "should_refuse": True, "refused_pred": False, "r5": None, "r20": None},
    ]
    s = _build_subsets(records)
    assert s["v1_core"]["recall_at_5"] == 1.0
    assert s["v1_core"]["false_refusal_rate"] == 0.5
    assert s["v1_core"]["refusal_accuracy"] == 1.0
    assert s["colloquial_all"]["n"] == 3 and s["colloquial_all"]["n_refuse"] == 1
    assert s["colloquial_all"]["recall_at_5"] == 0.5 and s["colloquial_all"]["false_refusal_rate"] == 0.5
    assert s["colloquial_all"]["refusal_accuracy"] == 0.0
    assert s["colloquial_new15"]["refusal_accuracy"] == 0.0


def test_evaluate_writes_subsets_and_predictions(tmp_path, monkeypatch):
    import app.evaluator as ev

    fake_settings = SimpleNamespace(eval_dir=tmp_path, llm_faithfulness_enabled=False, faithfulness_sample_size=30)
    monkeypatch.setattr(ev, "get_settings", lambda: fake_settings)
    hit = SimpleNamespace(chunk=SimpleNamespace(chunk_id="g1"), score=0.95, rerank_score=None)
    trace = SimpleNamespace(
        final_hits=[hit],
        vector_hits=[hit],
        fused_hits=[hit],
        threshold_refused=False,
        top1_score=0.95,
    )

    class R:
        def retrieve(self, q, config="C", top_k=5, city=None):
            return trace

    class J:
        available = False

    class L:
        available = False

    items = [
        {"id": "1", "question": "q1", "type": "colloquial", "colloquial": True, "colloquial_group": "probe10", "gold_answer": "x", "gold_chunk_ids": ["g1"], "should_refuse": False},
        {"id": "2", "question": "q2", "type": "colloquial", "colloquial": True, "colloquial_group": "new15", "gold_answer": "", "gold_chunk_ids": [], "should_refuse": True},
    ]
    report = evaluate(R(), items, configs=["C"], judges=J(), llm=L(), run_faithfulness=False)
    m = report.metrics[0]
    sub = m.generation_quality["subsets"]
    assert sub["colloquial_all"]["n"] == 2 and sub["colloquial_probe10"]["recall_at_5"] == 1.0
    assert sub["colloquial_all"]["n_refuse"] == 1 and sub["colloquial_all"]["refusal_accuracy"] == 0.0
    assert sub["v1_core"]["n"] == 0 and sub["v1_core"]["recall_at_5"] is None
    preds = json.loads((tmp_path / "predictions_C.json").read_text(encoding="utf-8"))
    assert len(preds) == 2 and preds[0]["r5"] == 1.0 and preds[1]["should_refuse"] is True


def test_render_markdown_contains_subset_tables():
    mod = _load_run_eval()
    sub = {
        "all": {"n": 100, "n_answer": 83, "n_refuse": 17, "recall_at_5": 0.9, "recall_at_20": 0.98, "refusal_accuracy": 1.0, "false_refusal_rate": 0.02},
        "colloquial_all": {"n": 25, "n_answer": 23, "n_refuse": 2, "recall_at_5": 0.8, "recall_at_20": 0.9, "refusal_accuracy": 0.5, "false_refusal_rate": 0.1},
        "colloquial_probe10": {"n": 10, "n_answer": 10, "n_refuse": 0, "recall_at_5": 0.75, "recall_at_20": 1.0, "refusal_accuracy": None, "false_refusal_rate": 0.1},
    }
    m = EvalMetrics(config="C", sample_count=100, generation_quality={"subsets": sub})
    report = EvalReport(eval_set="eval_set.json（n=100）", metrics=[m], generated_at="2026-12-28")
    md = mod.render_markdown(report)
    assert "### 2.1 子集对照" in md
    assert "0.5000" in md and "—" in md and "既有口语探针（10：10/0）" in md
