"""评测执行器（方案书 §六）：A/B/C/D 对照、Recall@5/20、拒答准确率、忠实度、坏例清单。

口径：
- Recall@5：gold_chunk_ids 在最终 top5 中的命中比例（非拒答题）；
- Recall@20：检索阶段候选池（A=纯向量 top20，其余=RRF 融合 top20）命中率；
- 拒答准确率：应拒答题中被判拒答的比例；误拒率：非拒答题被误拒的比例；
- 拒答判据：默认阈值口径；若 `judges.available`（配置了 LLM_API_KEY 且 LLM_JUDGE_ENABLED=true），
  自动叠加 LLM 无依据判官双向兜底，并在 `generation_quality['refusal_judge_used']` 记录；
- 忠实度与生成质量：仅配置了 `LLM_API_KEY` 且 `LLM_FAITHFULNESS_ENABLED=true` 时实测生成 +
  LLM 判官打分，否则 `faithfulness=None` 并写明原因，绝不填假数；
- P95 延迟：单题检索耗时（ms）的 95 分位（不含判官与生成耗时）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.generation.refusal import decide_refusal
from app.retrieval.hybrid import HybridRetriever
from app.schemas import EvalMetrics, EvalReport

REQUIRED_FIELDS = {"id", "question", "type", "gold_answer", "gold_chunk_ids", "should_refuse"}


def load_eval_set(path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else (get_settings().eval_dir / "eval_set.json")
    if not p.exists():
        raise FileNotFoundError(f"评测集不存在：{p}（先运行 scripts/make_eval_set.py）")
    items = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(items, dict):
        items = items.get("items", [])
    for item in items:
        missing = REQUIRED_FIELDS - set(item)
        if missing:
            raise ValueError(f"评测样本 {item.get('id')} 缺字段：{sorted(missing)}")
    return items


def _recall(gold: list[str], chunk_ids: list[str]) -> float:
    if not gold:
        return 1.0
    hit = len(set(gold) & set(chunk_ids)) / len(set(gold))
    return round(hit, 4)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(s[idx], 2)


def _sample_evenly(items: list[dict], n: int) -> list[dict]:
    if n <= 0 or not items:
        return []
    if n >= len(items):
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def _summarize_subset(recs: list[dict]) -> dict:
    ans = [r for r in recs if not r["should_refuse"]]
    ref = [r for r in recs if r["should_refuse"]]
    return {
        "n": len(recs),
        "n_answer": len(ans),
        "n_refuse": len(ref),
        "recall_at_5": round(sum(r["r5"] for r in ans) / len(ans), 4) if ans else None,
        "recall_at_20": round(sum(r["r20"] for r in ans) / len(ans), 4) if ans else None,
        "refusal_accuracy": round(sum(1 for r in ref if r["refused_pred"]) / len(ref), 4) if ref else None,
        "false_refusal_rate": round(sum(1 for r in ans if r["refused_pred"]) / len(ans), 4) if ans else None,
    }


def _build_subsets(records: list[dict]) -> dict[str, dict]:
    col = [r for r in records if r["colloquial"]]
    return {
        "all": _summarize_subset(records),
        "v1_core": _summarize_subset([r for r in records if not r["colloquial"]]),
        "colloquial_all": _summarize_subset(col),
        "colloquial_probe10": _summarize_subset([r for r in col if r["colloquial_group"] == "probe10"]),
        "colloquial_new15": _summarize_subset([r for r in col if r["colloquial_group"] == "new15"]),
    }


def evaluate(
    retriever: HybridRetriever,
    items: list[dict],
    configs: list[str] | None = None,
    eval_set_name: str = "eval_set.json",
    city: str | None = None,
    judges=None,
    llm=None,
    run_faithfulness: bool = True,
) -> EvalReport:
    s = get_settings()
    if judges is None:
        from app.generation.judge import get_default_judges

        judges = get_default_judges()
    if llm is None:
        from app.generation.llm import LLMClient, fallback_answer

        llm = LLMClient()
    else:
        from app.generation.llm import fallback_answer

    judge_on = bool(getattr(judges, "available", False))
    faith_on = bool(
        run_faithfulness
        and s.llm_faithfulness_enabled
        and getattr(llm, "available", False)
    )
    faith_note = (
        f"已用 LLM 判官实测（抽样 {s.faithfulness_sample_size} 条非拒答题生成答案）"
        if faith_on
        else "未配置 LLM_API_KEY（或 LLM_FAITHFULNESS_ENABLED=false），未运行生成与 LLM 判官；人工抽样核对见 docs/faithfulness_sample30.md"
    )

    configs = configs or ["A", "B", "C"]
    metrics: list[EvalMetrics] = []
    for cfg in configs:
        recalls_5: list[float] = []
        recalls_20: list[float] = []
        refusal_hits = 0
        refusal_total = 0
        false_refusals = 0
        answer_total = 0
        by_type: dict[str, list[float]] = {}
        latencies: list[float] = []
        badcases: list[dict] = []
        per_item: list[dict] = []
        judge_calls = judge_unknown = judge_rescues = judge_blocks = 0

        # 先缓存本轮每个非拒答题的 trace，避免忠实度阶段重复检索
        traces: dict[str, object] = {}
        for item in items:
            t0 = time.perf_counter()
            trace = retriever.retrieve(item["question"], config=cfg, top_k=5, city=city or item.get("city"))
            latencies.append((time.perf_counter() - t0) * 1000)
            traces[item["id"]] = trace
            gold = item["gold_chunk_ids"]
            decision = decide_refusal(trace, judges=judges)
            refused_pred = decision.refused
            if decision.judge_verdict:
                judge_calls += 1
                if decision.judge_verdict == "unknown":
                    judge_unknown += 1
                if decision.source == "judge_rescue":
                    judge_rescues += 1
                elif decision.source == "judge_block":
                    judge_blocks += 1

            rec_base = {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "colloquial": bool(item.get("colloquial")),
                "colloquial_group": item.get("colloquial_group", ""),
                "should_refuse": bool(item["should_refuse"]),
                "refused_pred": refused_pred,
                "decision_source": decision.source,
                "judge_verdict": decision.judge_verdict,
            }
            if item["should_refuse"]:
                refusal_total += 1
                per_item.append({**rec_base, "r5": None, "r20": None, "top5": [h.chunk.chunk_id for h in trace.final_hits[:5]]})
                if refused_pred:
                    refusal_hits += 1
                else:
                    badcases.append(
                        {
                            "id": item["id"],
                            "type": item["type"],
                            "category": "生成越界/应拒答未拒答",
                            "confidence": decision.score,
                            "signal": decision.signal,
                            "decision_source": decision.source,
                            "judge_verdict": decision.judge_verdict,
                            "top1": trace.final_hits[0].chunk.chunk_id if trace.final_hits else None,
                        }
                    )
                continue

            answer_total += 1
            top5 = [h.chunk.chunk_id for h in trace.final_hits[:5]]
            pool20 = trace.vector_hits[:20] if cfg == "A" else trace.fused_hits[:20]
            top20 = [h.chunk.chunk_id for h in pool20]
            r5, r20 = _recall(gold, top5), _recall(gold, top20)
            per_item.append({**rec_base, "r5": r5, "r20": r20, "top5": top5})
            recalls_5.append(r5)
            recalls_20.append(r20)
            by_type.setdefault(item["type"], []).append(r5)
            if refused_pred:
                false_refusals += 1
                badcases.append(
                    {
                        "id": item["id"],
                        "type": item["type"],
                        "category": "非拒答题误拒（阈值偏高/判官未救回）",
                        "confidence": decision.score,
                        "signal": decision.signal,
                        "decision_source": decision.source,
                        "judge_verdict": decision.judge_verdict,
                        "gold_chunk_ids": gold,
                    }
                )
            if r5 == 0:
                if r20 > 0:
                    category = "重排排错" if cfg in {"C", "D"} else "排序靠后（top20 内未进 top5）"
                else:
                    category = "表格解析错/切分丢信息（需按题型核对）" if item["type"] == "table" else "检索未召回"
                badcases.append(
                    {
                        "id": item["id"],
                        "type": item["type"],
                        "category": category,
                        "confidence": decision.score,
                        "signal": decision.signal,
                        "gold_chunk_ids": gold,
                        "top5": top5,
                    }
                )

        gen_quality: dict = {
            "refusal_judge_used": judge_on,
            "judge_calls": judge_calls,
            "judge_unknown": judge_unknown,
            "judge_rescues": judge_rescues,
            "judge_blocks": judge_blocks,
            "subsets": _build_subsets(per_item),
        }
        out_dir = s.eval_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"predictions_{cfg}.json").write_text(
            json.dumps(per_item, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if faith_on:
            from app.generation.citations import build_context

            answer_items = [i for i in items if not i["should_refuse"]]
            sample = _sample_evenly(answer_items, s.faithfulness_sample_size)
            f_scores: list[float] = []
            rel_scores: list[float] = []
            comp_scores: list[float] = []
            details: list[dict] = []
            for item in sample:
                trace = traces[item["id"]]
                context, citations = build_context(trace.final_hits)
                gen_err = ""
                try:
                    answer = llm.generate(item["question"], context)
                except Exception as e:
                    answer = fallback_answer(trace.final_hits, citations)
                    gen_err = f"{type(e).__name__}: {e}"
                qv = judges.faithfulness(item["question"], answer, trace.final_hits, item.get("gold_answer", ""))
                if qv.score is not None:
                    f_scores.append(qv.score)
                if qv.relevance is not None:
                    rel_scores.append(qv.relevance)
                if qv.completeness is not None:
                    comp_scores.append(qv.completeness)
                details.append(
                    {
                        "id": item["id"],
                        "type": item["type"],
                        "question": item["question"],
                        "gold_answer": item.get("gold_answer", ""),
                        "answer": answer,
                        "faithfulness": qv.score,
                        "relevance": qv.relevance,
                        "completeness": qv.completeness,
                        "unsupported_claims": qv.unsupported_claims,
                        "gen_error": gen_err,
                        "judge_error": qv.error,
                    }
                )
                if qv.score is not None and qv.score < 1.0:
                    badcases.append(
                        {
                            "id": item["id"],
                            "type": item["type"],
                            "category": "忠实度扣分（存在资料外陈述）",
                            "faithfulness": qv.score,
                            "unsupported_claims": qv.unsupported_claims[:3],
                        }
                    )
            n = max(1, len(f_scores))
            gen_quality.update(
                {
                    "faithfulness_sampled": len(sample),
                    "faithfulness_judged": len(f_scores),
                    "relevance": round(sum(rel_scores) / len(rel_scores), 4) if rel_scores else None,
                    "completeness": round(sum(comp_scores) / len(comp_scores), 4) if comp_scores else None,
                    "llm_generate_errors": sum(1 for d in details if d["gen_error"]),
                    "judge_errors": sum(1 for d in details if d["judge_error"]),
                }
            )
            faith_val = round(sum(f_scores) / n, 4) if f_scores else None
            out_dir = s.eval_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"faithfulness_details_{cfg}.json").write_text(
                json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            faith_val = None

        metrics.append(
            EvalMetrics(
                config=cfg,
                recall_at_5=round(sum(recalls_5) / len(recalls_5), 4) if recalls_5 else 0.0,
                recall_at_20=round(sum(recalls_20) / len(recalls_20), 4) if recalls_20 else 0.0,
                refusal_accuracy=round(refusal_hits / refusal_total, 4) if refusal_total else 0.0,
                false_refusal_rate=round(false_refusals / answer_total, 4) if answer_total else 0.0,
                faithfulness=faith_val,
                faithfulness_note=faith_note,
                generation_quality=gen_quality,
                p95_latency_ms=_p95(latencies),
                sample_count=len(items),
                recall_by_type={k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())},
                badcases=badcases,
            )
        )
    return EvalReport(
        eval_set=eval_set_name,
        metrics=metrics,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
