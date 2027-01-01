"""四维评测指标纯函数实现：全部可按原始 JSON 复算，禁止主观「感觉变好」。"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from app.agent.tools.registry import canonical_args_hash
from app.evaluator import _recall
from app.evidence.models import BoundingBox


def cer(pred: str, gold: str) -> float:
    """字符错误率：Levenshtein 编辑距离 / 金标长度。"""
    a, b = (pred or "").strip(), (gold or "").strip()
    if not b:
        return 0.0 if not a else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return round(prev[-1] / len(b), 4)


def map_at_05(pred_boxes: list[dict[str, Any]], gold_boxes: list[dict[str, Any]]) -> float:
    """按类别计算 mAP@0.5（单图平均精度，宏平均跨类）。"""
    by_class: dict[str, tuple[list[tuple[float, list[float]]], list[list[float]]]] = defaultdict(lambda: ([], []))
    for b in pred_boxes:
        coords = b.get("bbox") or []
        if len(coords) == 4:
            by_class[b.get("label", "")][0].append((float(b.get("conf", 1.0)), coords))
    for b in gold_boxes:
        coords = b.get("bbox") or []
        if len(coords) == 4:
            by_class[b.get("label", "")][1].append(coords)
    aps = []
    for cls, (preds, golds) in by_class.items():
        if not golds:
            continue
        preds.sort(key=lambda x: -x[0])
        hits, precision_sum = 0, 0.0
        matched: set[int] = set()
        for _, coords in preds:
            pbox = BoundingBox(x0=coords[0], y0=coords[1], x1=coords[2], y1=coords[3])
            best_idx, best_iou = -1, 0.0
            for i, g in enumerate(golds):
                if i in matched:
                    continue
                gbox = BoundingBox(x0=g[0], y0=g[1], x1=g[2], y1=g[3])
                iou = pbox.iou(gbox)
                if iou > best_iou:
                    best_idx, best_iou = i, iou
            if best_idx >= 0 and best_iou >= 0.5:
                matched.add(best_idx)
                hits += 1
            precision_sum += hits / (len(preds) if len(preds) else 1)
        aps.append(precision_sum / len(golds))
    return round(sum(aps) / len(aps), 4) if aps else 0.0


def retrieval_metrics(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """samples: [{id, type, gold_chunk_ids, top5, top20}]。"""
    ans = [s for s in samples if not s.get("should_refuse")]
    r5 = [_recall(s["gold_chunk_ids"], s["top5"]) for s in ans]
    r20 = [_recall(s["gold_chunk_ids"], s["top20"]) for s in ans]
    by_type: dict[str, list[float]] = defaultdict(list)
    for s, v in zip(ans, r5):
        by_type[s.get("type", "unknown")].append(v)
    return {
        "n": len(ans),
        "recall_at_5": round(sum(r5) / len(r5), 4) if r5 else 0.0,
        "recall_at_20": round(sum(r20) / len(r20), 4) if r20 else 0.0,
        "by_type_r5": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())},
    }


def vqa_metrics(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """samples: [{id, category, gold, pred, counterfactual: bool}]。"""
    cf = [s for s in samples if s.get("counterfactual")]
    normal = [s for s in samples if not s.get("counterfactual") and s.get("category") != "open"]
    obj = [s for s in normal if s.get("category") in ("color", "count", "spatial", "sign")]
    return {
        "objective_accuracy": round(sum(str(s.get("pred", "")).strip() == str(s.get("gold", "")).strip()
                                        for s in obj) / len(obj), 4) if obj else 0.0,
        "counterfactual_hallucination_rate": round(sum(not s.get("pred_refused", False) for s in cf) / len(cf), 4) if cf else 0.0,
        "n_objective": len(obj), "n_counterfactual": len(cf),
    }


def trajectory_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Agent 轨迹指标：TCR / ToolAcc / ArgAcc / Redundant / Loop / Recovery / HITL。"""
    if not runs:
        return {"n": 0, "tcr": 0.0}
    n = len(runs)
    tcr = sum(bool(r.get("success")) for r in runs) / n
    step_total = step_ok = arg_ok = 0
    redundant = loops = recovery = recovery_total = 0
    l2_executed_without_approval = 0
    hashes: dict[str, int] = defaultdict(int)
    for r in runs:
        for call in r.get("tool_calls", []):
            step_total += 1
            if call.get("status") == "succeeded":
                step_ok += 1
            if call.get("args_valid", True):
                arg_ok += 1
            h = canonical_args_hash(call.get("tool_name", ""), call.get("args") or {})
            hashes[h] += 1
        if r.get("injected_failure"):
            recovery_total += 1
            recovery += int(bool(r.get("success")))
        loops += int(bool(r.get("loop_blocked")))
        if r.get("l2_without_approval"):
            l2_executed_without_approval += 1
    dup_calls = sum(max(0, c - 1) for c in hashes.values())
    return {
        "n": n,
        "tcr": round(tcr, 4),
        "tool_selection_accuracy": round(step_ok / step_total, 4) if step_total else 0.0,
        "argument_schema_compliance": round(arg_ok / step_total, 4) if step_total else 0.0,
        "redundant_call_rate": round(dup_calls / step_total, 4) if step_total else 0.0,
        "loop_exhaustion_rate": round(loops / n, 4),
        "recovery_success_rate": round(recovery / recovery_total, 4) if recovery_total else 0.0,
        "l2_unapproved_executions": l2_executed_without_approval,
    }
