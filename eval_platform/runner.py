"""评测执行器：统一汇总四维指标、与基线对比、生成黑白 Markdown 与坏例 JSON。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from eval_platform.metrics import cer, map_at_05, retrieval_metrics, trajectory_metrics, vqa_metrics

DEFAULT_GATES = {
    "retrieval.recall_at_5": 0.9398,
    "agent.tcr": 0.85,
    "agent.argument_schema_compliance": 0.98,
    "agent.l2_unapproved_executions": 0.0,
    "vqa.objective_accuracy": 0.85,
    "vqa.counterfactual_hallucination_rate": 0.05,
}


def flatten(metrics: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for group, val in metrics.items():
        if isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, (int, float)):
                    out[f"{group}.{k}"] = float(v)
    return out


def check_gates(flat: dict[str, float], gates: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """lower_better 指标反向比较；输出全部门禁结果，供 CI 阻断。"""
    rules = gates or DEFAULT_GATES
    issues: list[dict[str, Any]] = []
    for key, threshold in rules.items():
        if key not in flat:
            continue
        actual = flat[key]
        lower_better = "hallucination" in key or "unapproved" in key or "redundant" in key or "rate" in key and "success" not in key and "accuracy" not in key and "compliance" not in key and "tcr" not in key and "recall" not in key
        ok = actual <= threshold if lower_better else actual >= threshold
        if not ok:
            issues.append({"gate": key, "actual": actual, "threshold": threshold, "direction": "<=" if lower_better else ">="})
    return issues


def run_suite(spec: dict[str, Any], gates: dict[str, float] | None = None) -> dict[str, Any]:
    retrieval = retrieval_metrics(spec.get("retrieval") or [])
    vqa = vqa_metrics(spec.get("vqa") or [])
    trajectory = trajectory_metrics(spec.get("trajectory") or [])
    vision_rows = spec.get("vision") or []
    vision = {
        "cer": round(sum(cer(r.get("pred", ""), r.get("gold", "")) for r in vision_rows) / len(vision_rows), 4)
        if vision_rows else 0.0,
        "map_at_05": round(sum(map_at_05(r.get("pred_boxes", []), r.get("gold_boxes", []))
                               for r in vision_rows) / len(vision_rows), 4) if vision_rows else 0.0,
        "n": len(vision_rows),
    }
    metrics = {"retrieval": retrieval, "vqa": vqa, "agent": trajectory, "vision": vision}
    flat = flatten(metrics)
    all_gates = dict(gates or DEFAULT_GATES)
    # 未提交样本的维度不触发门禁，避免空输入误报
    if not (spec.get("vqa") or []):
        all_gates = {k: v for k, v in all_gates.items() if not k.startswith("vqa.")}
    if not (spec.get("trajectory") or []):
        all_gates = {k: v for k, v in all_gates.items() if k not in ("agent.tcr", "agent.argument_schema_compliance")}
    badcases = [s for s in (spec.get("retrieval") or []) if s.get("top5") and _recall(s["gold_chunk_ids"], s["top5"]) == 0.0]
    badcases += [s for s in (spec.get("vqa") or []) if str(s.get("pred", "")).strip() != str(s.get("gold", "")).strip()]
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
        "flat": flat,
        "gates_failed": check_gates(flat, all_gates),
        "badcases": badcases,
    }


def _recall(gold: list[str], top5: list[str]) -> float:
    if not gold:
        return 1.0
    return len(set(gold) & set(top5)) / len(set(gold))


def render_markdown(result: dict[str, Any]) -> str:
    """黑白表格报告，无彩色与配图（符合项目文档约定）。"""
    lines = ["# 统一评测平台报告", "", f"生成时间：{result['generated_at']}", "", "## 1. 指标总览", "", "| 指标 | 实测值 |", "|---|---:|"]
    for k, v in sorted(result["flat"].items()):
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 2. 门禁结果", ""]
    fails = result["gates_failed"]
    if not fails:
        lines.append("全部门禁通过。")
    else:
        lines.append("| 门禁 | 实测 | 阈值 | 方向 |")
        lines.append("|---|---:|---:|---|")
        for f in fails:
            lines.append(f"| {f['gate']} | {f['actual']} | {f['threshold']} | {f['direction']} |")
    lines += ["", "## 3. 坏例清单", ""]
    bad = result["badcases"]
    if not bad:
        lines.append("无坏例。")
    else:
        lines.append("| ID | 类型 | 输入/金标 | 预测 |")
        lines.append("|---|---|---|---|")
        for b in bad[:50]:
            lines.append(f"| {b.get('id', '')} | {b.get('type', b.get('category', ''))} | "
                         f"{str(b.get('gold', b.get('question', '')))[:80]} | {str(b.get('pred', ''))[:80]} |")
    return "\n".join(lines) + "\n"


def save_report(result: dict[str, Any], out_dir: str | Path = "data/eval") -> tuple[Path, Path]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    md = d / "platform_report.md"
    js = d / "platform_report.json"
    md.write_text(render_markdown(result), encoding="utf-8")
    js.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return md, js
