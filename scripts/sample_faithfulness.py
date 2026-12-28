# -*- coding: utf-8 -*-
"""分层抽样 30 条做忠实度评估与人工核对表（方案书 §六 忠实度人工抽样 30 条）。

两种模式自动切换（绝不混淆口径）：
1. 配置了 LLM_API_KEY：先做 LLM 服务 ping 预检，失败直接退出且不覆盖任何已有产物；
   预检通过后走 LLM 生成 + LLM 判官评分。人工核对结论读写独立文件
   `data/eval/faithfulness_human_review_llm.json`，绝不继承降级摘录时代的旧人工标签。
2. 未配置 LLM_API_KEY（key 为空）：走降级模式（返回检索片段原文），人工复核文件为
   `data/eval/faithfulness_human_review.json`，结论仅代表降级摘录，不代表 LLM 生成忠实度。

用法:
    D:/Anaconda3/python.exe scripts/sample_faithfulness.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.evaluator import load_eval_set  # noqa: E402
from app.generation.citations import build_context, page_label  # noqa: E402
from app.generation.judge import LLMJudges  # noqa: E402
from app.generation.llm import LLMClient, fallback_answer  # noqa: E402
from app.generation.prompts import REFUSAL_MESSAGE  # noqa: E402
from app.generation.refusal import decide_refusal  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402

ALLOCATION = {"single_hop": 8, "multi_hop": 6, "table": 6, "scan": 4, "refuse": 6}
TYPE_CN = {
    "single_hop": "单跳",
    "multi_hop": "多跳",
    "table": "表格",
    "scan": "扫描件",
    "refuse": "拒答",
}


def _even_pick(pool: list[dict], k: int) -> list[dict]:
    if len(pool) <= k:
        return pool
    return [pool[int(i * len(pool) / k)] for i in range(k)]


def _norm_text(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", s or "")


def _bigram_recall(gold: str, source: str) -> float:
    g = _norm_text(gold)
    s = _norm_text(source)
    if not g:
        return 1.0
    grams = [g[i : i + 2] for i in range(max(1, len(g) - 1))]
    hit = sum(1 for bg in grams if bg in s)
    return round(hit / len(grams), 4)


def _citation_marks_valid(answer: str, n_citations: int) -> bool:
    marks = [int(x) for x in re.findall(r"\[(\d{1,2})\]", answer)]  # 排除 [2017] 等公文号
    return all(1 <= m <= n_citations for m in marks)


def _is_self_refusal(answer: str) -> bool:
    """LLM 按系统提示词自行回答拒答文案时也计为拒答，避免拒答句被当普通答案算指标。"""
    head = re.sub(r"[\s「」『』\"'。]+", "", (answer or "")[:80])
    return "资料中未找到相关内容" in head or head.startswith("请明确城市")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--merge-review",
        action="store_true",
        help="只把人工复核文件合并进已有 faithfulness_sample30.json 并重算汇总/MD，不重新调用模型",
    )
    args = ap.parse_args()

    s = get_settings()
    out_json = s.eval_dir / "faithfulness_sample30.json"
    out_md = ROOT / "docs" / "faithfulness_sample30.md"
    llm_available_flag = bool(s.llm_api_key)
    review_name = "faithfulness_human_review_llm.json" if llm_available_flag else "faithfulness_human_review.json"
    review_path = s.eval_dir / review_name

    if args.merge_review:
        if not out_json.exists():
            print(f"[中止] 找不到已有结果 {out_json}，无法 --merge-review", file=sys.stderr)
            return 4
        old = json.loads(out_json.read_text(encoding="utf-8"))
        records = old.get("records", [])
        mode_old = old.get("mode", "")
        if (llm_available_flag and "LLM 生成" not in mode_old) or (not llm_available_flag and "LLM 生成" in mode_old):
            print(f"[中止] 已有结果 mode={mode_old!r} 与当前 LLM_API_KEY 模式不一致，拒绝混并", file=sys.stderr)
            return 4
        human_review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
        for r in records:
            hr = human_review.get(r["id"], {})
            if isinstance(hr, dict):
                r["human_verdict"] = hr.get("verdict", "")
                r["human_note"] = hr.get("note", "")
            r["unsupported_claims"] = [
                u for u in (r.get("unsupported_claims") or []) if u and u != "无依据的原句"
            ]
        mode = mode_old.replace("（人工复核列待核对）", "")
        return _write_outputs(records, mode, llm_available_flag, review_name, out_json, out_md)

    llm = LLMClient()
    if llm.available:
        ok, detail = llm.ping(timeout=60.0)
        if not ok:
            print(
                f"[中止] LLM_API_KEY 非空，但 LLM 服务预检失败：{detail}。"
                "未写入任何文件，原有降级/历史结果保持不变。",
                file=sys.stderr,
            )
            return 2
        print(f"[预检通过] LLM 服务可用：{detail}")

    review_name = "faithfulness_human_review_llm.json" if llm.available else "faithfulness_human_review.json"
    review_path = s.eval_dir / review_name
    human_review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}

    items = load_eval_set()
    sample: list[dict] = []
    for t, k in ALLOCATION.items():
        sample.extend(_even_pick([i for i in items if i["type"] == t], k))
    assert len(sample) == 30

    retriever = HybridRetriever()
    judges = LLMJudges(llm=llm)
    mode = "LLM 生成 + LLM 判官" if llm.available else "降级模式（返回检索片段原文；非 LLM 生成答案）"

    records = []
    for idx, item in enumerate(sample, start=1):
        trace = retriever.retrieve(item["question"], config="C", top_k=5, city=item.get("city"))
        decision = decide_refusal(trace, judges=judges)
        context, citations = build_context(trace.final_hits)
        gen_error = ""
        judge_error = ""
        unsupported_claims: list[str] = []
        q_score = q_rel = q_comp = None

        if decision.refused:
            answer = REFUSAL_MESSAGE
            refused = True
            answer_source = "refusal"
        elif llm.available:
            try:
                answer = llm.generate(item["question"], context)
                answer_source = "llm"
                refused = _is_self_refusal(answer)
            except Exception as e:
                answer = fallback_answer(trace.final_hits, citations)
                answer_source = "fallback"
                gen_error = f"{type(e).__name__}: {e}"
                refused = False
        else:
            answer = fallback_answer(trace.final_hits, citations)
            answer_source = "degraded_excerpt"
            refused = False

        cited_text = "\n".join(h.chunk.content for h in trace.final_hits[:5])
        top_ids = {c.chunk_id for c in citations}
        gold_hit = bool(set(item["gold_chunk_ids"]) & top_ids) if not item["should_refuse"] else None
        bigram_cov = _bigram_recall(item["gold_answer"], cited_text) if not item["should_refuse"] else None
        marks_ok = _citation_marks_valid(answer, len(citations))

        if llm.available and not refused and answer_source == "llm":
            qv = judges.faithfulness(item["question"], answer, trace.final_hits, item.get("gold_answer", ""))
            q_score, q_rel, q_comp = qv.score, qv.relevance, qv.completeness
            judge_error = qv.error
            unsupported_claims = qv.unsupported_claims

        hr = human_review.get(item["id"], {}) if isinstance(human_review.get(item["id"], {}), dict) else {}
        records.append(
            {
                "seq": idx,
                "id": item["id"],
                "type": item["type"],
                "type_cn": TYPE_CN.get(item["type"], item["type"]),
                "question": item["question"],
                "gold_answer": item.get("gold_answer", ""),
                "refused": refused,
                "answer_source": answer_source,
                "threshold_refused": decision.threshold_refused,
                "decision_source": decision.source,
                "judge_verdict": decision.judge_verdict,
                "answer": answer,
                "gold_in_citations": gold_hit,
                "gold_bigram_coverage": bigram_cov,
                "citation_marks_valid": marks_ok,
                "llm_faithfulness": q_score,
                "llm_relevance": q_rel,
                "llm_completeness": q_comp,
                "unsupported_claims": unsupported_claims,
                "gen_error": gen_error,
                "judge_error": judge_error,
                "citations": [
                    {
                        "index": c.index,
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "page_label": page_label(c.page, c.page_end),
                        "page": c.page,
                        "page_end": c.page_end,
                        "source_url": c.source_url,
                        "content": next(
                            (h.chunk.content for h in trace.final_hits if h.chunk.chunk_id == c.chunk_id),
                            c.excerpt,
                        ),
                    }
                    for c in citations
                ],
                "human_verdict": hr.get("verdict", ""),
                "human_note": hr.get("note", ""),
            }
        )
    return _write_outputs(records, mode, llm.available, review_name, out_json, out_md)


def _write_outputs(records, mode, llm_available, review_name, out_json, out_md) -> int:
    non_refuse = [r for r in records if r["type"] != "refuse"]
    refuse = [r for r in records if r["type"] == "refuse"]
    gold_hit_rate = sum(1 for r in non_refuse if r["gold_in_citations"]) / len(non_refuse)
    avg_cov = sum(r["gold_bigram_coverage"] for r in non_refuse) / len(non_refuse)
    marks_ok_rate = sum(1 for r in records if r["citation_marks_valid"]) / len(records)
    refuse_correct = sum(1 for r in refuse if r["refused"]) / len(refuse)
    false_refuse = sum(1 for r in non_refuse if r["refused"])

    fvals = [r["llm_faithfulness"] for r in records if r["llm_faithfulness"] is not None]
    rel_vals = [r["llm_relevance"] for r in records if r["llm_relevance"] is not None]
    comp_vals = [r["llm_completeness"] for r in records if r["llm_completeness"] is not None]
    llm_gen_count = sum(1 for r in records if r["answer_source"] == "llm")
    fallback_gen_count = sum(1 for r in records if r["answer_source"] == "fallback")
    gen_err_count = sum(1 for r in records if r["gen_error"])
    judge_err_count = sum(1 for r in records if r["judge_error"])

    reviewed = [r for r in records if r["human_verdict"]]
    human_pass = sum(1 for r in reviewed if r["human_verdict"] in {"合格", "通过", "忠实且可溯源"})
    faith_mean = round(sum(fvals) / len(fvals), 4) if fvals else None
    rel_mean = round(sum(rel_vals) / len(rel_vals), 4) if rel_vals else None
    comp_mean = round(sum(comp_vals) / len(comp_vals), 4) if comp_vals else None

    summary = {
        "mode": mode,
        "gold_in_citations_rate": round(gold_hit_rate, 4),
        "avg_bigram_coverage": round(avg_cov, 4),
        "citation_marks_valid_rate": round(marks_ok_rate, 4),
        "refuse_correct_rate": round(refuse_correct, 4),
        "non_refuse_false_refuse_count": false_refuse,
        "llm_generated_count": llm_gen_count,
        "fallback_count": fallback_gen_count,
        "gen_error_count": gen_err_count,
        "judge_error_count": judge_err_count,
        "llm_faithfulness_mean": faith_mean,
        "llm_faithfulness_scored_count": len(fvals),
        "relevance_mean": rel_mean,
        "completeness_mean": comp_mean,
        "human_review_file": review_name,
        "human_reviewed_count": len(reviewed),
        "human_pass_rate": round(human_pass / len(reviewed), 4) if reviewed else None,
    }
    generated_at = datetime.now(timezone.utc).isoformat()
    out_json.write_text(
        json.dumps({"mode": mode, "generated_at": generated_at, "summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 忠实度与 30 条人工抽样核对",
        "",
        f"生成时间：{generated_at} ｜ 模式：**{mode}**",
        "",
        "## 1. 汇总指标",
        "",
        "| 指标 | 实测值 | 说明 |",
        "|---|---|---|",
        f"| 抽样条数 | {len(records)} | 分层：单跳 8 / 多跳 6 / 表格 6 / 扫描件 4 / 拒答 6 |",
        f"| LLM 实际生成答案条数 / 降级回退条数 | {llm_gen_count} / {fallback_gen_count} | 降级回退=调用 LLM 异常后返回原文摘录（gen_error>0 条） |",
        f"| gold 原文块进入引用 top5 比例（非拒答 24 条） | {gold_hit_rate:.4f} | 检索侧指标：答案依据是否进入引用 |",
        f"| 参考答案字符二元组在引用原文中的平均覆盖率 | {avg_cov:.4f} | 检索侧指标：引用原文包含参考答案要点的程度 |",
        f"| 引用编号格式合法率 | {marks_ok_rate:.4f} | 所有 [n] 均指向真实引用编号（含降级摘录） |",
        f"| 拒答题正确拒答率（6 条） | {refuse_correct:.4f} | 当前模式下实测（LLM 模式含无依据判官复核） |",
        f"| 非拒答题被误拒条数（24 条） | {false_refuse} | 当前模式下实测（含 LLM 自行拒答与判官判拒） |",
    ]
    if llm_available:
        lines += [
            f"| **LLM 生成答案忠实度均值** | **{faith_mean if faith_mean is not None else '无有效样本'}** | LLM 判官实测，有效评分 {len(fvals)} 条（判官失败 {judge_err_count} 条） |",
            f"| 相关性均值 / 完整性均值（1.0 制） | {rel_mean} / {comp_mean} | 由 1–5 分换算为 0–1 |",
        ]
    if reviewed:
        lines.append(
            f"| 已完成人工复核条数 / 合格率 | {len(reviewed)} / 30（{human_pass / len(reviewed):.4f}） | "
            f"来源 `{review_name}`，结论分布：{dict(Counter(r['human_verdict'] for r in reviewed))} |"
        )
    else:
        lines.append(f"| 已完成人工复核条数 | 0 / 30 | 需逐条核对第 3 节模型回答后写入 `{review_name}` |")

    lines += [
        "",
        "## 2. 逐条核对汇总表",
        "",
        "| # | 题号 | 题型 | 问题 | 参考答案 | 拒答 | 忠实度 | 相关/完整 | 人工核对结论 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        q = r["question"].replace("|", "/")
        ga = (r["gold_answer"] or "（应拒答）").replace("|", "/")
        lf = "—" if r["llm_faithfulness"] is None else f"{r['llm_faithfulness']:.2f}"
        rc = "—" if r["llm_relevance"] is None else f"{r['llm_relevance']:.1f}/{r['llm_completeness']:.1f}"
        hv = r["human_verdict"] or "待人工核对"
        notes = []
        if r["unsupported_claims"]:
            notes.append("无依据句：" + "；".join(r["unsupported_claims"][:3]).replace("|", "/"))
        if r["gen_error"]:
            notes.append("生成异常降级：" + r["gen_error"][:60].replace("|", "/"))
        if r["judge_error"]:
            notes.append("判官异常：" + r["judge_error"][:60].replace("|", "/"))
        if r["human_note"]:
            notes.append(r["human_note"].replace("|", "/"))
        lines.append(f"| {r['seq']} | {r['id']} | {r['type_cn']} | {q} | {ga} | {'是' if r['refused'] else '否'} | {lf} | {rc} | {hv} | {'；'.join(notes)} |")

    lines += ["", "## 3. 模型回答原文与依据（供逐条人工复核）", ""]
    for r in records:
        cites = "；".join(f"[{c['index']}] {c['title']} {c['page_label']}" for c in r["citations"])
        lines += [
            f"### {r['seq']}. {r['id']}（{r['type_cn']}）",
            f"- 问题：{r['question']}",
            f"- 参考答案：{r['gold_answer'] or '（应拒答）'}",
            f"- 系统回答（来源 {r['answer_source']}，拒答={r['refused']}，阈值拒={r['threshold_refused']}，判官={r['judge_verdict'] or '未用'}）：",
            "",
            "```text",
            r["answer"],
            "```",
            f"- 引用列表：{cites}",
            f"- LLM 判官：忠实度={r['llm_faithfulness']}，相关性={r['llm_relevance']}，完整性={r['llm_completeness']}，无依据句={r['unsupported_claims'] or '无'}",
        ]
        if r["gen_error"] or r["judge_error"]:
            lines.append(f"- 异常记录：gen_error={r['gen_error'] or '无'}；judge_error={r['judge_error'] or '无'}")
        lines.append("")

    lines += [
        "## 4. 复核方式与口径说明",
        "",
        (
            "- 本次为 **LLM 生成 + LLM 判官** 模式：`llm_faithfulness` 为判官给出的 supported_claims/total_claims，非降级摘录指标。"
            if llm_available
            else "- 本次为 **降级模式**：返回检索片段原文，「摘录本身是否原文」恒为真，不能等同于 LLM 生成答案的忠实度。"
        ),
        f"- 本模式人工复核结论独立存于 `data/eval/{review_name}`（格式 `{{id: {{\"verdict\": ..., \"note\": ...}}}}`），与降级模式的人工复核文件隔离，不会互相污染。填写后重跑本脚本即可并入汇总表。",
        "- 人工复核评分口径：`合格`（答案事实均被引用支撑且无关键遗漏）/ `部分覆盖`（有依据但遗漏关键点）/ `不相关或误拒`（跑题、编造或本应回答却拒答）。",
        "- LLM 服务预检失败时脚本直接退出（exit 2），不会写入任何文件，避免把降级摘录误标为 LLM 结果。",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入 {out_json} 与 {out_md}")
    print(
        f"LLM生成 {llm_gen_count}，降级回退 {fallback_gen_count}，生成异常 {gen_err_count}，判官失败 {judge_err_count}，"
        f"忠实度均值 {faith_mean}（n={len(fvals)}），拒答正确率 {refuse_correct:.4f}，非拒答误拒 {false_refuse} 条"
    )
    # 若 LLM 模式下发生降级回退或判官评分缺失，显式返回非零，提醒调用方结果不完整
    if llm_available and (fallback_gen_count > 0 or judge_err_count > 0 or not fvals):
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
