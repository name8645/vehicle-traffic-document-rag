# -*- coding: utf-8 -*-
"""对比「纯阈值」与「阈值 + LLM 无依据判官」的拒答表现（评测集 75 条 + 短口语探针）。

未配置 LLM_API_KEY 时：只输出纯阈值实测与判官不可用说明，不用模拟判官冒充真实指标。
配置 LLM_API_KEY 后：同一批检索结果同时跑两种拒答策略，输出真实对照。

用法:
    D:/Anaconda3/python.exe scripts/eval_refusal_judge.py --config C
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.evaluator import load_eval_set  # noqa: E402
from app.generation.judge import LLMJudges  # noqa: E402
from app.generation.refusal import decide_refusal, refusal_signal, should_refuse  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402

# 短口语探针：均为文档库内有明确依据的问题（人工核对过对应条款/表格）
COLLOQUIAL_PROBES = [
    ("闯红灯扣几分", "163号令 一次记6分 不按交通信号灯指示通行"),
    ("车子年检去哪办", "164号令第五十四条 向车辆管理所申请检验合格标志"),
    ("不戴头盔罚多少钱", "道路交通安全法第八十九条 警告或五元以上五十元以下罚款"),
    ("号牌丢了怎么补办", "162号令 机动车号牌灭失、丢失补领"),
    ("换驾驶证要啥材料", "162号令第六十三条 期满换证材料"),
    ("摩托车不戴头盔扣几分", "163号令 驾驶摩托车不戴安全头盔记分"),
    ("实习期多长时间", "162号令第七十六条 12个月为实习期"),
    ("酒驾扣几分", "163号令第八条 饮酒后驾驶记12分"),
    ("车卖掉过户要什么材料", "164号令/上海规范 转让登记材料"),
    ("驾照期满换证去哪办", "上海驾驶证业务规范/162号令 期满换证"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="C")
    args = ap.parse_args()
    s = get_settings()
    judges = LLMJudges()
    if judges.available:
        ok, detail = judges.llm.ping(timeout=60.0)
        if not ok:
            print(
                f"[中止] 检测到 LLM_API_KEY，但 LLM 服务预检失败（{detail}）。"
                "拒绝在判官不可达时跑出全为 unknown 回退的伪对照结果。",
                file=sys.stderr,
            )
            return 2
        print(f"[预检通过] LLM 可用，ping 返回：{detail}")
    retriever = HybridRetriever()
    items = load_eval_set()

    rows = []
    audit_rows = []
    for it in items:
        trace = retriever.retrieve(it["question"], config=args.config, top_k=5, city=it.get("city"))
        score, signal = refusal_signal(trace)
        th_refused = should_refuse(trace.final_hits, confidence=score, signal=signal)
        d_judge = decide_refusal(trace, judges=judges) if judges.available else None
        # 统计必须用布尔值 d_judge.refused，不能放 RefusalDecision 对象（对象真值恒为真）
        rows.append({"id": it["id"], "ref": it["should_refuse"], "th": th_refused, "judge": d_judge.refused if d_judge else th_refused})
        audit_rows.append(
            {
                "id": it["id"],
                "type": it["type"],
                "should_refuse": it["should_refuse"],
                "threshold_refused": th_refused,
                "judge_refused": d_judge.refused if d_judge else None,
                "judge_verdict": d_judge.judge_verdict if d_judge else "",
                "decision_source": d_judge.source if d_judge else "",
                "judge_reason": d_judge.judge_reason if d_judge else "",
            }
        )
    def stats(key: str) -> tuple[float, float]:
        ref_items = [r for r in rows if r["ref"]]
        ans_items = [r for r in rows if not r["ref"]]
        ra = sum(1 for r in ref_items if r[key]) / len(ref_items)
        frr = sum(1 for r in ans_items if r[key]) / len(ans_items)
        return round(ra, 4), round(frr, 4)

    th_ra, th_frr = stats("th")
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": args.config,
        "judge_available": judges.available,
        "threshold_only": {"refusal_accuracy": th_ra, "false_refusal_rate": th_frr},
    }

    # 短口语探针（答案库内有，期望不拒答）
    probes = []
    for q, note in COLLOQUIAL_PROBES:
        trace = retriever.retrieve(q, config=args.config, top_k=5)
        sc, sig = refusal_signal(trace)
        th_r = should_refuse(trace.final_hits, confidence=sc, signal=sig)
        pr_d = decide_refusal(trace, judges=judges) if judges.available else None
        pr = pr_d.refused if pr_d else None
        top1_rr = trace.final_hits[0].rerank_score if trace.final_hits and trace.final_hits[0].rerank_score is not None else None
        probes.append(
            {
                "query": q,
                "top1_rerank": top1_rr,
                "threshold_refused": th_r,
                "judge_refused": pr,
                "judge_verdict": pr_d.judge_verdict if pr_d else "",
                "decision_source": pr_d.source if pr_d else "",
                "expect_basis": note,
            }
        )
    probe_th_fr = sum(1 for p in probes if p["threshold_refused"]) / len(probes)
    result["colloquial_probes"] = probes
    result["colloquial_probe_false_refusal_threshold"] = round(probe_th_fr, 4)

    if judges.available:
        j_ra, j_frr = stats("judge")
        unknown_n = sum(1 for r in audit_rows if r["judge_verdict"] == "unknown")
        result["threshold_plus_judge"] = {
            "refusal_accuracy": j_ra,
            "false_refusal_rate": j_frr,
            "judge_rescues": sum(1 for r in audit_rows if r["decision_source"] == "judge_rescue"),
            "judge_blocks": sum(1 for r in audit_rows if r["decision_source"] == "judge_block"),
            "judge_unknown": unknown_n,
            "colloquial_probe_rescues": sum(1 for p in probes if p["decision_source"] == "judge_rescue"),
        }
        result["details"] = audit_rows
        result["colloquial_probe_false_refusal_judge"] = round(sum(1 for p in probes if p["judge_refused"]) / len(probes), 4)
        print(f"[评测集 {args.config}] 纯阈值：拒答准确率 {th_ra:.4f}，误拒率 {th_frr:.4f}")
        print(
            f"[评测集 {args.config}] 阈值+判官：拒答准确率 {j_ra:.4f}，误拒率 {j_frr:.4f} "
            f"（救回 {result['threshold_plus_judge']['judge_rescues']}，拦截 {result['threshold_plus_judge']['judge_blocks']}，unknown {unknown_n}）"
        )
    else:
        result["note"] = "未配置 LLM_API_KEY，LLM 判官未运行；阈值+判官列留空，不填模拟值。"
        print(f"[评测集 {args.config}] 纯阈值：拒答准确率 {th_ra:.4f}，误拒率 {th_frr:.4f}；判官未启用（无 LLM_API_KEY）")
    print(f"[短口语探针 {len(probes)} 条] 纯阈值误拒率 {probe_th_fr:.4f}" + (
        f"，阈值+判官误拒率 {result['colloquial_probe_false_refusal_judge']:.4f}" if judges.available else ""
    ))
    for p in probes:
        rr = f"{p['top1_rerank']:.3f}" if p["top1_rerank"] is not None else "None"
        print(
            f"  - {p['query']}：top1重排={rr}，阈值拒答={p['threshold_refused']}，判官拒答={p['judge_refused']}"
            + (f"（{p['decision_source']}/{p['judge_verdict']}）" if p["judge_verdict"] else "")
        )

    out = s.eval_dir / "refusal_judge_comparison.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
