# -*- coding: utf-8 -*-
"""视觉基准与 Agent 任务集校验：Schema、文件存在性、唯一 ID、数量下限、无跨集合源泄漏。

用法：
    D:/Anaconda3/python.exe scripts/validate_datasets.py
    D:/Anaconda3/python.exe scripts/validate_datasets.py --json-out data/eval/dataset_validation.json
退出码 0 表示全部通过。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "eval" / "benchmarks"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate() -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}

    # ---- D-TextLayout ----
    tl = _load(BENCH / "text_layout" / "manifest.json")
    stats["text_layout"] = len(tl["samples"])
    if len(tl["samples"]) < 20:
        errors.append("D-TextLayout 样本数不足 20")
    ids = [s["id"] for s in tl["samples"]]
    if len(ids) != len(set(ids)):
        errors.append("D-TextLayout 存在重复 ID")
    for s in tl["samples"]:
        img = BENCH / s["image"]
        if not img.is_file():
            errors.append(f"D-TextLayout 缺图：{s['image']}")
        if s["subset"] not in ("clean", "degraded"):
            errors.append(f"D-TextLayout 非法子集：{s['id']} {s['subset']}")
        if s["subset"] == "degraded" and not s.get("degradation"):
            errors.append(f"D-TextLayout 退化样本未标退化类型：{s['id']}")
        if not s.get("lines"):
            errors.append(f"D-TextLayout 空文本行：{s['id']}")
        for ln in s.get("lines", []):
            x0, y0, x1, y1 = ln["bbox"]
            if not (0 <= x0 <= x1 <= s["width"] and 0 <= y0 <= y1 <= s["height"]):
                errors.append(f"D-TextLayout bbox 越界：{s['id']}")
                break
        for tb in s.get("tables", []):
            cells = tb.get("cells") or []
            if len(cells) != tb["rows"] or any(len(row) != tb["cols"] for row in cells):
                errors.append(f"D-TextLayout 表格维度不一致：{s['id']}")

    # ---- D-TrafficDet ----
    td = _load(BENCH / "traffic_det" / "manifest.json")
    stats["traffic_det"] = len(td["samples"])
    if len(td["samples"]) < 40:
        errors.append("D-TrafficDet 样本数不足 40")
    ids = [s["id"] for s in td["samples"]]
    if len(ids) != len(set(ids)):
        errors.append("D-TrafficDet 存在重复 ID")
    subset_counter: dict[str, int] = {}
    for s in td["samples"]:
        subset_counter[s["subset"]] = subset_counter.get(s["subset"], 0) + 1
        if not (BENCH / s["image"]).is_file():
            errors.append(f"D-TrafficDet 缺图：{s['image']}")
        label_file = BENCH / s.get("label_file", "")
        if not label_file.is_file():
            errors.append(f"D-TrafficDet 缺 YOLO 标签：{s['id']}")
        elif len([ln for ln in label_file.read_text(encoding="utf-8").splitlines() if ln.strip()]) != len(s["labels"]):
            errors.append(f"D-TrafficDet 标签行数与标注不一致：{s['id']}")
        if not s["labels"]:
            errors.append(f"D-TrafficDet 无目标标注：{s['id']}")
        for lb in s["labels"]:
            x0, y0, x1, y1 = lb["bbox_xyxy"]
            if not (0 <= x0 < x1 <= s["width"] and 0 <= y0 < y1 <= s["height"]):
                errors.append(f"D-TrafficDet bbox 越界：{s['id']}")
                break
            if lb["class"] not in td["class_list"]:
                errors.append(f"D-TrafficDet 未知类别：{lb['class']}")
    stats["traffic_det_subsets"] = subset_counter
    for required in ("day", "night", "occluded"):
        if subset_counter.get(required, 0) < 5:
            errors.append(f"D-TrafficDet 子集 {required} 样本不足")

    # ---- D-VQA-Auto ----
    vq = _load(BENCH / "vqa_auto" / "manifest.json")
    stats["vqa_auto"] = len(vq["samples"])
    if len(vq["samples"]) < 40:
        errors.append("D-VQA-Auto 样本数不足 40")
    ids = [s["id"] for s in vq["samples"]]
    if len(ids) != len(set(ids)):
        errors.append("D-VQA-Auto 存在重复 ID")
    n_cf = 0
    for s in vq["samples"]:
        if not (BENCH / s["image"]).is_file():
            errors.append(f"D-VQA-Auto 缺图：{s['image']}")
        if not s.get("question") or not s.get("gold"):
            errors.append(f"D-VQA-Auto 缺 question/gold：{s['id']}")
        if s.get("counterfactual"):
            n_cf += 1
            if s["gold"] != "否":
                errors.append(f"D-VQA-Auto 反事实 gold 应为否：{s['id']}")
    if n_cf < 10:
        errors.append("D-VQA-Auto 反事实题不足 10 条")
    stats["vqa_counterfactual"] = n_cf

    # ---- D-Video-Event ----
    ve = _load(BENCH / "video_event" / "manifest.json")
    stats["video_event"] = len(ve["samples"])
    if len(ve["samples"]) < 30:
        errors.append("D-Video-Event 样本数不足 30")
    ids = [s["id"] for s in ve["samples"]]
    if len(ids) != len(set(ids)):
        errors.append("D-Video-Event 存在重复 ID")
    for s in ve["samples"]:
        if not (BENCH / s["video"]).is_file():
            errors.append(f"D-Video-Event 缺视频：{s['video']}")
        for ev in s.get("events", []):
            dur = float(ev["end_s"]) - float(ev["start_s"])
            if dur < 1.0 or dur > 2.5:
                errors.append(f"D-Video-Event 事件时长越界：{s['id']} {dur:.2f}s")
            if ev["start_s"] < 0 or ev["end_s"] > s["duration_s"]:
                errors.append(f"D-Video-Event 事件越界：{s['id']}")

    # ---- Agent 任务集 ----
    at = _load(BENCH / "agent_task_set.json")
    stats["agent_tasks"] = at["count"]
    if at["count"] < 180:
        errors.append("Agent 任务集不足 180 条")
    tasks = at["tasks"]
    ids = [t["id"] for t in tasks]
    if len(ids) != len(set(ids)):
        errors.append("Agent 任务集存在重复 ID")
    eval_set = _load(ROOT / "data" / "eval" / "eval_set.json")
    eval_ids = {x["id"] for x in eval_set}
    eval_chunks = {c for x in eval_set for c in (x.get("gold_chunk_ids") or [])}
    known_tools = {
        "hybrid_retrieve", "compare_articles", "get_article_context", "image_ocr_layout",
        "detect_traffic_objects", "recognize_traffic_signs", "recognize_plate",
        "parse_table_structure", "vlm_inspect", "score_calculator",
        "penalty_and_deadline_calc", "video_extract_events", "transcribe_audio",
        "image_similarity_search", "build_comparison_table", "export_report",
    }
    for t in tasks:
        for field in ("id", "query", "category", "expected_tools", "gold_source"):
            if field not in t:
                errors.append(f"Agent 任务缺字段 {field}：{t.get('id')}")
        for tool in t["expected_tools"]:
            if tool not in known_tools:
                errors.append(f"Agent 任务引用未注册工具 {tool}：{t['id']}")
        if t["gold_source"] == "eval_set" and not t["gold_chunk_ids"] and not t["should_refuse"]:
            errors.append(f"eval_set 来源的非拒答任务缺 gold_chunk_ids：{t['id']}")
        for cid in t["gold_chunk_ids"]:
            if cid not in eval_chunks:
                errors.append(f"gold_chunk_ids 非 eval_set 既有值：{t['id']} {cid}")
        if t["category"] == "approval" and "export_report" in t["expected_tools"] and not t["must_approve"]:
            errors.append(f"导出报告任务未标 must_approve：{t['id']}")
    # eval_set 完整性（拒答/非拒答隔离）
    if len(eval_ids) != len(eval_set):
        errors.append("eval_set 存在重复 ID")

    # ---- 跨集合源泄漏：四个视觉集合图像/视频内容 SHA256 不得重复 ----
    hashes: dict[str, str] = {}
    leaks: list[str] = []
    for ds, key in (("text_layout", "image"), ("traffic_det", "image"), ("vqa_auto", "image")):
        for s in _load(BENCH / ds / "manifest.json")["samples"]:
            p = BENCH / s[key]
            if not p.is_file():
                continue
            digest = _sha256_file(p)
            if digest in hashes:
                leaks.append(f"{ds}/{s['id']} 与 {hashes[digest]} 图像内容相同")
            hashes[digest] = f"{ds}/{s['id']}"
    for s in ve["samples"]:
        p = BENCH / s["video"]
        if not p.is_file():
            continue
        digest = _sha256_file(p)
        if digest in hashes:
            leaks.append(f"video_event/{s['id']} 与 {hashes[digest]} 内容相同")
        hashes[digest] = f"video_event/{s['id']}"
    if leaks:
        errors.extend(leaks[:10])
    stats["unique_visual_assets"] = len(hashes)

    return {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
        "checked_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="视觉基准与 Agent 任务集校验")
    ap.add_argument("--json-out", default="data/eval/dataset_validation.json")
    args = ap.parse_args()
    result = validate()
    out = ROOT / args.json_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
