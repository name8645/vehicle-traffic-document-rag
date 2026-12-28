"""拒答阈值标定：按评测集扫描两类拒答判据的阈值。

口径（见 app/generation/refusal.py）：
- vector：原始 query 与向量 top20 命中的最高余弦相似度（配置 A/B）
- rerank：配置 C 的 top1 cross-encoder 重排分 logit（配置 C/D）

对每种判据输出应拒答题/非拒答题分布、阈值扫描表与推荐阈值
（在非拒答题误拒率 <= --max-false-refuse 前提下拒答准确率最高，并列取阈值中点）。
结果写入 data/eval/threshold_calibration.json。

用法：D:/Anaconda3/python.exe scripts/calibrate_threshold.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.evaluator import load_eval_set
from app.retrieval.hybrid import HybridRetriever


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[idx], 4)


def _dist(vals: list[float]) -> dict:
    return {
        "n": len(vals),
        "min": round(min(vals), 4),
        "p25": _quantile(vals, 0.25),
        "median": round(statistics.median(vals), 4),
        "p75": _quantile(vals, 0.75),
        "max": round(max(vals), 4),
    }


def _sweep(refuse_scores: list[float], answer_scores: list[float], grid: list[float], max_frr: float) -> dict:
    rows = []
    for th in grid:
        acc = sum(1 for c in refuse_scores if c < th) / len(refuse_scores) if refuse_scores else 0.0
        frr = sum(1 for c in answer_scores if c < th) / len(answer_scores) if answer_scores else 0.0
        rows.append({"threshold": th, "refusal_accuracy": round(acc, 4), "false_refuse_rate": round(frr, 4)})
    feasible = [r for r in rows if r["false_refuse_rate"] <= max_frr]
    if not feasible:
        return {"recommended_threshold": 0.0, "sweep": rows}
    # 目标：拒答准确率 - 误拒率（两者同权）
    for r in feasible:
        r["objective"] = round(r["refusal_accuracy"] - r["false_refuse_rate"], 4)
    best_obj = max(r["objective"] for r in feasible)
    # 允许 1 道题（1/n_refuse）的松弛，取满足目标的最宽松阈值，避免贴在单个样本分数上
    slack = (1.0 / len(refuse_scores) if refuse_scores else 0.0) + 0.01  # +0.01 容忍 objective 四舍五入误差
    near = [r for r in feasible if r["objective"] >= best_obj - slack - 1e-9]
    recommended = near[0]["threshold"]
    return {
        "recommended_threshold": recommended,
        "plateau": [near[0]["threshold"], near[-1]["threshold"]],
        "objective": best_obj,
        "sweep": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-false-refuse", type=float, default=0.05, help="允许的非拒答题误拒率上限")
    ap.add_argument("--out", default=str(ROOT / "data" / "eval" / "threshold_calibration.json"))
    args = ap.parse_args()

    items = load_eval_set()
    s = get_settings()
    retriever = HybridRetriever()

    vec_refuse, vec_answer = [], []
    rr_refuse, rr_answer = [], []
    detail = []
    for item in items:
        vh = retriever.vector_store.search(item["question"], top_k=s.vector_top_k)
        vconf = round(max((h.score for h in vh), default=0.0), 6)
        trace = retriever.retrieve(item["question"], config="C", top_k=5, city=item.get("city"))
        rr = [h.rerank_score for h in trace.final_hits if h.rerank_score is not None]
        rscore = round(max(rr), 6) if rr else None
        (vec_refuse if item["should_refuse"] else vec_answer).append(vconf)
        if rscore is not None:
            (rr_refuse if item["should_refuse"] else rr_answer).append(rscore)
        detail.append(
            {
                "id": item["id"],
                "type": item["type"],
                "should_refuse": item["should_refuse"],
                "vector_confidence": vconf,
                "rerank_top1": rscore,
            }
        )

    vec_grid = [round(0.30 + 0.01 * i, 2) for i in range(61)]
    # 重排分可能是 sigmoid 概率（bge-reranker，0~1）或 logit（mmarco ONNX），按实际取值范围选扫描网格
    rr_all = rr_refuse + rr_answer
    if rr_all and min(rr_all) >= 0.0 and max(rr_all) <= 1.0:
        rr_grid = [round(0.01 * i, 2) for i in range(101)]
    else:
        rr_grid = [round(-6.0 + 0.1 * i, 1) for i in range(181)]
    vec_res = _sweep(vec_refuse, vec_answer, vec_grid, args.max_false_refuse)
    rr_res = _sweep(rr_refuse, rr_answer, rr_grid, args.max_false_refuse)

    result = {
        "threshold_in_use": {
            "vector": s.refuse_score_threshold,
            "rerank": s.refuse_rerank_threshold,
        },
        "recommended": {
            "vector": vec_res["recommended_threshold"],
            "rerank": rr_res["recommended_threshold"],
        },
        "plateau": {"vector": vec_res.get("plateau"), "rerank": rr_res.get("plateau")},
        "constraint": {"max_false_refuse_rate": args.max_false_refuse},
        "dist": {
            "vector": {"refuse": _dist(vec_refuse), "answer": _dist(vec_answer)},
            "rerank": {"refuse": _dist(rr_refuse), "answer": _dist(rr_answer)},
        },
        "sweep": {"vector": vec_res["sweep"], "rerank": rr_res["sweep"]},
        "detail": detail,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"约束：非拒答题误拒率 <= {args.max_false_refuse}")
    for name, res in (("vector", vec_res), ("rerank", rr_res)):
        d = result["dist"][name]
        print(f"[{name}] 应拒答 {d['refuse']}")
        print(f"[{name}] 非拒答 {d['answer']}")
        th = res["recommended_threshold"]
        row = min(res["sweep"], key=lambda r: abs(r["threshold"] - th))
        print(
            f"[{name}] 推荐阈值 {th}（平台区间 {res['plateau']}，当前 {result['threshold_in_use'][name]}）"
            f" → 拒答准确率 {row['refusal_accuracy']:.4f}，误拒率 {row['false_refuse_rate']:.4f}"
        )
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()
