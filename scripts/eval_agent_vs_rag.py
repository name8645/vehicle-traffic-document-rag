"""原 /chat 与 LangGraph /agent/chat 同条件对照评测脚本（说明书 §5.3）。

用法（使用 D 盘 Anaconda Python）：
  D:/Anaconda3/python.exe scripts/eval_agent_vs_rag.py --limit 6 --llm-provider local
  # GPU 空闲或云端充值后跑全量 100 条（支持断点续跑）：
  D:/Anaconda3/python.exe scripts/eval_agent_vs_rag.py --limit 100 --llm-provider local --resume

说明：
- 直接调用生产路由函数 app.api.chat.chat 与 app.api.agent.agent_chat（mode=json），口径与线上完全一致；
- 说明书中的 data/eval/eval_set_v2.json 不存在，项目实际的 v2 100 条评测集为 data/eval/eval_set.json；
- 拒答指标同时给出「判官判定口径」（与 docs/eval_report.md 主表一致，取 decision.refused）和
  「最终响应口径」（含 LLM 生成后自拒答）；
- 所有数字均来自本次实际运行并写入 JSON/MD，绝不填预估数；不足 100 条时报告显著标注为 pilot 子集。
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.chat import chat as baseline_chat
from app.agent import build_graph
from app.agent.graph import MAX_TOOL_ROUNDS
from app.config import get_settings
from app.generation.judge import clear_judge_cache
from app.generation.llm import LLMClient
from app.generation.prompts import PROMPT_VERSION
from app.retrieval.hybrid import HybridRetriever
from app.schemas import ChatRequest

SPEC_BASELINE = {
    "recall_at_5": 0.9398,
    "recall_at_20": 0.9880,
    "refusal_accuracy": 1.0,
    "false_refusal_rate": 0.0120,
    "source": "docs/eval_report.md 配置 C（2026-12-29 全量 GPU、100 条 v2、提示词 v1.1、生成前判官口径）",
}


def load_items(path: Path) -> tuple[list[dict], str]:
    note = ""
    actual = path
    if not actual.exists() and actual.name == "eval_set_v2.json":
        actual = actual.with_name("eval_set.json")
        note = f"说明书指定的 eval_set_v2.json 不存在，已自动改用项目实际的 v2 评测集 {actual.relative_to(ROOT)}。"
    data = json.loads(actual.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("items", [])
    return data, note


def stratified_pick(items: list[dict], limit: int) -> list[dict]:
    if limit <= 0 or limit >= len(items):
        return list(items)
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(str(it.get("type") or "other"), []).append(it)
    picked: list[dict] = []
    keys = sorted(groups)
    idx = 0
    while len(picked) < limit:
        progressed = False
        for k in keys:
            g = groups[k]
            pos = idx
            if pos < len(g) and len(picked) < limit:
                cand = g[pos]
                if cand not in picked:
                    picked.append(cand)
                    progressed = True
        # 部分组提前耗尽时，从头补齐剩余未选样本
        if not progressed:
            for it in items:
                if it not in picked:
                    picked.append(it)
                    if len(picked) >= limit:
                        break
        idx += 1
    return picked[:limit]


def recall_at(gold: list[str], ids: list[str]) -> float:
    if not gold:
        return 1.0
    g = set(gold)
    return round(len(g & set(ids)) / len(g), 4)


def _apply_provider(provider: str, model: str | None, base_url: str | None) -> dict:
    s = get_settings()
    orig = {k: getattr(s, k) for k in ("llm_provider", "llm_base_url", "llm_model", "llm_api_key")}
    if provider in ("local", "api"):
        s.llm_provider = provider
        s.llm_base_url = (base_url or getattr(s, f"{provider}_llm_base_url")).rstrip("/")
        s.llm_model = model or getattr(s, f"{provider}_llm_model")
        s.llm_api_key = getattr(s, f"{provider}_llm_api_key")
    clear_judge_cache()
    return orig


def _restore_provider(orig: dict) -> None:
    s = get_settings()
    for k, v in orig.items():
        setattr(s, k, v)
    clear_judge_cache()


def _summarize(recs: list[dict], side: str) -> dict:
    ans = [r for r in recs if not r["should_refuse"]]
    ref = [r for r in recs if r["should_refuse"]]

    def avg(vals):
        vals = [float(v) for v in vals]
        return round(sum(vals) / len(vals), 4) if vals else None

    lats = sorted(float(r[f"{side}_latency_ms"]) for r in recs)
    p50 = round(lats[len(lats) // 2] / 1000.0, 2) if lats else 0.0
    p95_idx = min(len(lats) - 1, int(round(0.95 * (len(lats) - 1)))) if lats else 0
    p95 = round(lats[p95_idx] / 1000.0, 2) if lats else 0.0
    out = {
        "n": len(recs),
        "n_answer": len(ans),
        "n_refuse": len(ref),
        "recall_at_5": avg([r[f"{side}_r5"] for r in ans]),
        "recall_at_20": avg([r[f"{side}_r20"] for r in ans]),
        "refusal_accuracy_decide": round(sum(1 for r in ref if r[f"{side}_decision_refused"]) / len(ref), 4) if ref else None,
        "false_refusal_rate_decide": round(sum(1 for r in ans if r[f"{side}_decision_refused"]) / len(ans), 4) if ans else None,
        "refusal_accuracy_final": round(sum(1 for r in ref if r[f"{side}_refused"]) / len(ref), 4) if ref else None,
        "false_refusal_rate_final": round(sum(1 for r in ans if r[f"{side}_refused"]) / len(ans), 4) if ans else None,
        "avg_latency_s": round(avg([r[f"{side}_latency_ms"] for r in recs]) / 1000.0, 2),
        "p50_latency_s": p50,
        "p95_latency_s": p95,
    }
    if side == "agent":
        tc_counts = [len(r["agent_tool_calls"]) for r in recs]
        out["avg_tool_calls"] = round(sum(tc_counts) / len(tc_counts), 4) if tc_counts else 0.0
        out["queries_with_tool_calls_ratio"] = round(sum(1 for c in tc_counts if c > 0) / len(tc_counts), 4) if tc_counts else 0.0
        out["tool_name_counts"] = dict(Counter(tc["name"] for r in recs for tc in r["agent_tool_calls"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="原 RAG 与 LangGraph Agent 对照评测")
    parser.add_argument("--eval-set", default="data/eval/eval_set.json", help="评测集 JSON 路径")
    parser.add_argument("--limit", type=int, default=100, help="评测条数（<100 时按题型分层抽样并标注 pilot）")
    parser.add_argument("--config", default="C", choices=["A", "B", "C", "D"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--llm-provider", default="current", choices=["current", "local", "api"])
    parser.add_argument("--model", default=None, help="覆盖当前生效模型名（仅内存）")
    parser.add_argument("--base-url", default=None, help="覆盖当前生效 base_url（仅内存）")
    parser.add_argument("--checkpoint", default="logs/eval_agent_vs_rag_checkpoint.jsonl")
    parser.add_argument("--resume", action="store_true", help="跳过 checkpoint 中已完成样本")
    parser.add_argument("--out-json", default="logs/eval_agent_vs_rag_result.json")
    parser.add_argument("--md-out", default="docs/eval_agent_vs_rag.md")
    parser.add_argument("--note", default="", help="写入报告的环境/运行备注（如部分卸载、外部 GPU 任务）")
    args = parser.parse_args()

    items_all, set_note = load_items(ROOT / args.eval_set if not Path(args.eval_set).is_absolute() else Path(args.eval_set))
    items = stratified_pick(items_all, args.limit)

    orig = _apply_provider(args.llm_provider, args.model, args.base_url)
    s = get_settings()
    retriever = HybridRetriever()
    llm = LLMClient()
    signature = f"{llm.provider}|{llm.model}|{llm.base_url}|{args.config}|{args.top_k}"
    ckpt = ROOT / args.checkpoint
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if args.resume and ckpt.exists():
        skipped_mismatch = 0
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("signature") == signature:
                    done[rec["id"]] = rec
                else:
                    skipped_mismatch += 1
        print(f"[resume] 载入同配置已完成样本 {len(done)} 条（忽略不同模型/检索配置记录 {skipped_mismatch} 条）")
    print(f"[env] python={sys.executable} cuda={__import__('torch').cuda.is_available()} "
          f"provider={llm.provider} model={llm.model} base_url={llm.base_url} config={args.config} top_k={args.top_k}")

    compiled_agent = build_graph().compile()
    records: list[dict] = []
    t_start = time.time()
    try:
        for idx, it in enumerate(items, 1):
            iid = it["id"]
            if iid in done:
                print(f"[{idx}/{len(items)}] {iid} 跳过（checkpoint 已完成）", flush=True)
                records.append(done[iid])
                continue
            q = it["question"]
            city = it.get("city")
            req = ChatRequest(
                query=q, mode="json", config=args.config, top_k=args.top_k, city=city, use_rewrite=False
            )
            print(f"[{idx}/{len(items)}] {iid} ({it['type']}, should_refuse={it['should_refuse']}) {q[:50]}...", flush=True)

            # 基线：生产 /chat 函数
            tb0 = time.perf_counter()
            b_resp = baseline_chat(req)
            b_wall_ms = (time.perf_counter() - tb0) * 1000.0
            # 判官判定口径（不含生成自拒答）：用相同 trace 复算 decide_refusal，命中判官缓存时很快
            from app.api.chat import _get_judges
            from app.generation.refusal import decide_refusal
            b_trace = retriever.retrieve(q, config=args.config, top_k=args.top_k, city=city, use_rewrite=False)
            b_dec = decide_refusal(b_trace, judges=_get_judges())
            r20_ids = [h.chunk.chunk_id for h in (b_trace.fused_hits if args.config != "A" else b_trace.vector_hits)[:20]]
            b_cite_ids = [c.chunk_id for c in b_resp.citations if getattr(c, "kind", "") != "attachment"][:5]

            # Agent：与 app/api/agent.py 内部完全相同的 build_graph().compile().invoke 调用口径
            ta0 = time.perf_counter()
            a_st = compiled_agent.invoke(
                {
                    "query": req.query,
                    "mode": "json",
                    "config": req.config,
                    "top_k": req.top_k,
                    "city": req.city,
                    "use_rewrite": req.use_rewrite,
                    "attachment_ids": [],
                    "trace_id": f"eval_{iid}",
                }
            )
            a_wall_ms = (time.perf_counter() - ta0) * 1000.0
            a_tool_calls = list(a_st.get("tool_calls") or [])
            a_refused = bool(a_st.get("refused", False))
            a_trace = a_st.get("trace") or b_trace
            a_dec = a_st.get("decision") or b_dec
            a_final = [h for h in (a_trace.final_hits or []) if not str(h.chunk.doc_id).startswith("attachment")]
            a_cite_ids = [h.chunk.chunk_id for h in a_final[:5]]
            a_fused = [h.chunk.chunk_id for h in (a_trace.fused_hits or [])[:20]]
            gold = it.get("gold_chunk_ids") or []

            rec = {
                "signature": signature,
                "id": iid,
                "type": it["type"],
                "question": q,
                "should_refuse": bool(it["should_refuse"]),
                "baseline_r5": recall_at(gold, b_cite_ids),
                "baseline_r20": recall_at(gold, r20_ids),
                "baseline_decision_refused": bool(b_dec.refused),
                "baseline_refused": bool(b_resp.refused),
                "baseline_latency_ms": round(b_resp.latency_ms, 2),
                "baseline_wall_ms": round(b_wall_ms, 2),
                "baseline_answer": b_resp.answer,
                "agent_r5": recall_at(gold, a_cite_ids),
                "agent_r20": recall_at(gold, a_fused),
                "agent_decision_refused": bool(a_dec.refused),
                "agent_refused": a_refused,
                "agent_latency_ms": round(a_wall_ms, 2),
                "agent_wall_ms": round(a_wall_ms, 2),
                "agent_tool_calls": a_tool_calls,
                "agent_steps": list(a_st.get("steps") or []),
                "agent_answer": a_st.get("answer") or "",
            }
            records.append(rec)
            with ckpt.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  -> R5 {rec['baseline_r5']:.2f}/{rec['agent_r5']:.2f} "
                f"ref(b/a)={rec['baseline_refused']}/{rec['agent_refused']} "
                f"tc={len(rec['agent_tool_calls'])} t={rec['baseline_wall_ms']/1000:.1f}s/{rec['agent_wall_ms']/1000:.1f}s",
                flush=True,
            )
    finally:
        _restore_provider(orig)

    summary_b = _summarize(records, "baseline")
    summary_a = _summarize(records, "agent")
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "llm_provider": llm.provider,
        "llm_model": llm.model,
        "llm_base_url": llm.base_url,
        "prompt_version": PROMPT_VERSION,
        "config": args.config,
        "top_k": args.top_k,
        "use_rewrite": False,
        "max_tool_rounds": MAX_TOOL_ROUNDS,
        "eval_set": args.eval_set,
        "total_pool_size": len(items_all),
        "evaluated_n": len(records),
        "is_full_100": len(records) == 100 and len(items_all) == 100,
        "wall_minutes": round((time.time() - t_start) / 60.0, 2),
        "note": args.note,
        "eval_set_note": set_note,
    }
    out = {"meta": meta, "baseline": summary_b, "agent": summary_a, "spec_reference": SPEC_BASELINE, "records": records}
    out_json = ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = render_markdown(out)
    md_out = ROOT / args.md_out
    md_out.write_text(md, encoding="utf-8")
    print(f"[done] JSON -> {out_json}\n[done] MD   -> {md_out}\nBaseline={json.dumps(summary_b, ensure_ascii=False)}\nAgent={json.dumps(summary_a, ensure_ascii=False)}")


def render_markdown(out: dict) -> str:
    m = out["meta"]
    b = out["baseline"]
    a = out["agent"]
    ref = out["spec_reference"]
    scope_label = "全量 100 条实测" if m["is_full_100"] else f"小规模分层抽样实测（pilot，n={m['evaluated_n']}，非全量 100 条）"
    lines = [
        "# 原 RAG vs LangGraph Agent 对照评测",
        "",
        f"> 报告生成时间：{m['date']} ｜ 实测口径：**{scope_label}**",
        "> 本文数字全部由 `scripts/eval_agent_vs_rag.py` 实际运行生成，无任何预估或代填数据。",
        "",
        "## 1. 运行环境与口径",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| Python 解释器 | `{m['python']}`（Python {m['python_version']}） |",
        f"| 生效 LLM | `{m['llm_provider']}` / `{m['llm_model']}`（`{m['llm_base_url']}`） |",
        f"| 提示词版本 | `{m['prompt_version']}` |",
        f"| 检索配置 | `config={m['config']}`，`top_k={m['top_k']}`，`use_rewrite={m['use_rewrite']}` |",
        f"| Agent 循环上限 | `MAX_TOOL_ROUNDS={m['max_tool_rounds']}` |",
        f"| 评测集 | `{m['eval_set']}`（池大小 {m['total_pool_size']}，本次实测 {m['evaluated_n']} 条） |",
        f"| 总耗时 | {m['wall_minutes']} 分钟 |",
        f"| 运行备注 | {m['note'] or '无'} |",
        "",
    ]
    if m["eval_set_note"]:
        lines += [f"> 评测集说明：{m['eval_set_note']}", ""]

    lines += [
        "## 2. 指标对照",
        "",
        "### 2.1 本次同环境成对实测（唯一可直接横向比较的口径）",
        "",
        "| 指标 | 原 `/chat` | LangGraph `/agent/chat` |",
        "|---|---:|---:|",
        f"| 样本量（非拒答 / 拒答） | {b['n_answer']} / {b['n_refuse']} | {a['n_answer']} / {a['n_refuse']} |",
        f"| Recall@5（非拒答题） | {b['recall_at_5']} | {a['recall_at_5']} |",
        f"| Recall@20（候选池上限 20） | {b['recall_at_20']} | {a['recall_at_20']} |",
        f"| 拒答准确率（判官判定口径） | {b['refusal_accuracy_decide']} | {a['refusal_accuracy_decide']} |",
        f"| 误拒率（判官判定口径） | {b['false_refusal_rate_decide']} | {a['false_refusal_rate_decide']} |",
        f"| 拒答准确率（最终响应口径） | {b['refusal_accuracy_final']} | {a['refusal_accuracy_final']} |",
        f"| 误拒率（最终响应口径） | {b['false_refusal_rate_final']} | {a['false_refusal_rate_final']} |",
        f"| 平均工具调用次数 | — | {a['avg_tool_calls']} |",
        f"| 触发真实/回退工具调用的查询占比 | — | {a['queries_with_tool_calls_ratio']} |",
        f"| 平均端到端延迟（秒） | {b['avg_latency_s']} | {a['avg_latency_s']} |",
        f"| P50 / P95 端到端延迟（秒） | {b['p50_latency_s']} / {b['p95_latency_s']} | {a['p50_latency_s']} / {a['p95_latency_s']} |",
        "",
        f"工具调用分布：`{json.dumps(a.get('tool_name_counts', {}), ensure_ascii=False)}`。",
        "",
        "### 2.2 说明书引用的历史全量基线（仅作背景参照，不与子集/异构负载直接判胜负）",
        "",
        f"来源：{ref['source']}。",
        "",
        "| 指标 | 历史全量 C 基线 | 本次实测说明 |",
        "|---|---:|---|",
        f"| Recall@5 | {ref['recall_at_5']} | 本次样本量 n={m['evaluated_n']}、运行期 GPU 负载见备注，不作等价比对 |",
        f"| Recall@20 | {ref['recall_at_20']} | 同上 |",
        f"| 拒答准确率 | {ref['refusal_accuracy']} | 历史主表为判官判定口径 |",
        f"| 误拒率 | {ref['false_refusal_rate']} | 历史主表为判官判定口径 |",
        "",
        "说明书 §5.3 的「平均工具调用次数 > 1.0」判据需要修正理解：单事项问题调用 1 次 `hybrid_retrieve` 本身就是真实 function calling；",
        "对比/多子问题会触发单轮并行多工具或多轮调用使均值 >1，但它受题型结构影响，不能单独作为「真假 Agent」判据（真假看 `tool_calls` 是否真实发给模型并执行）。",
        "",
        "## 3. 逐题结果与坏例",
        "",
        "| ID | 类型 | 应拒答 | 原 RAG 拒答 | Agent 拒答 | Agent R@5 | 工具调用（轮次/名称） | 耗时 原/Agent (s) |",
        "|---|---|---|---|---|---:|---|---:|",
    ]
    for r in out["records"]:
        tcs = "; ".join(f"R{tc.get('round',1)}:{tc['name']}" for tc in r["agent_tool_calls"]) or "无"
        lines.append(
            f"| `{r['id']}` | {r['type']} | {int(r['should_refuse'])} | {int(r['baseline_refused'])} | "
            f"{int(r['agent_refused'])} | {r['agent_r5']} | {tcs} | {r['baseline_wall_ms']/1000:.1f} / {r['agent_wall_ms']/1000:.1f} |"
        )

    lines += [
        "",
        "## 4. 如何跑满 100 条并更新本文",
        "",
        "```bash",
        "# 建议在本机无其他 GPU 训练/测试任务时，全量 GPU 卸载 llama-server（-ngl 99）后执行：",
        "D:/Anaconda3/python.exe scripts/eval_agent_vs_rag.py --limit 100 --llm-provider local --resume",
        "",
        "# 若使用已充值的云端 API（如 DeepSeek），则不占本地生成显存：",
        "D:/Anaconda3/python.exe scripts/eval_agent_vs_rag.py --limit 100 --llm-provider api --model deepseek-flash --resume",
        "```",
        "",
        "- checkpoint 默认写入 `logs/eval_agent_vs_rag_checkpoint.jsonl`，中断后加 `--resume` 自动跳过已完成样本；更换模型或检索配置后请删除旧 checkpoint 再跑，避免混口径。",
        "- 按说明书 §5.3：若 Agent 全量指标退化，原 `/chat` 保持默认，Agent 仅作可选能力展示。",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
