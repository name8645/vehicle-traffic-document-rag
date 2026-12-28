# -*- coding: utf-8 -*-
"""一键评测：跑 A/B/C/D 对照并把指标表写入 docs/eval_report.md。

用法:
    D:/Anaconda3/python.exe scripts/run_eval.py
    D:/Anaconda3/python.exe scripts/run_eval.py --configs A,B,C

说明:
- 重跑前自动备份旧报告到 data/eval/backups/；
- §6（真实 LLM 判官与生成补测）独立存于 docs/eval_report_section6.md，重跑不会丢失；
- 判官/忠实度状态按本次实际配置与指标动态生成，不再写死“无 key/降级模式”。
"""
import argparse
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.evaluator import evaluate, load_eval_set  # noqa: E402
from app.generation.llm import LLMClient  # noqa: E402
from app.generation.prompts import PROMPT_VERSION  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402

SUBSET_LABELS = {
    "all": "全体样本",
    "v1_core": "v1 核心集（不含口语题）",
    "colloquial_all": "短口语合计",
    "colloquial_probe10": "其中：既有口语探针",
    "colloquial_new15": "其中：v2 新造口语题",
}


def _fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, (int, float)) else "—"


def _render_subsets(metrics: list) -> list[str]:
    if not metrics or not metrics[0].generation_quality.get("subsets"):
        return []
    keys = list(SUBSET_LABELS.keys())
    lines = [
        "",
        "### 2.1 子集对照（同一配置下各子集独立统计；分母为 0 记 `—`）",
        "",
        "| 子集（样本量：非拒/应拒） | " + " | ".join(f"{m.config} R@5" for m in metrics) + " | " + " | ".join(f"{m.config} R@20" for m in metrics) + " |",
        "|---|" + "---|" * (2 * len(metrics)),
    ]
    for k in keys:
        row_cells_r5, row_cells_r20 = [], []
        for m in metrics:
            s = m.generation_quality["subsets"].get(k)
            row_cells_r5.append(_fmt(s["recall_at_5"]) if s else "—")
            row_cells_r20.append(_fmt(s["recall_at_20"]) if s else "—")
        s0 = metrics[0].generation_quality["subsets"].get(k)
        head = f"{SUBSET_LABELS.get(k, k)}（{s0['n']}：{s0['n_answer']}/{s0['n_refuse']}）" if s0 else SUBSET_LABELS.get(k, k)
        lines.append("| " + head + " | " + " | ".join(row_cells_r5 + row_cells_r20) + " |")

    lines += [
        "",
        "| 子集 | " + " | ".join(f"{m.config} 拒答准确率" for m in metrics) + " | " + " | ".join(f"{m.config} 误拒率" for m in metrics) + " |",
        "|---|" + "---|" * (2 * len(metrics)),
    ]
    for k in keys:
        cells = []
        head = SUBSET_LABELS.get(k, k)
        for m in metrics:
            s = m.generation_quality["subsets"].get(k)
            cells.append(_fmt(s["refusal_accuracy"]) if s else "—")
        for m in metrics:
            s = m.generation_quality["subsets"].get(k)
            cells.append(_fmt(s["false_refusal_rate"]) if s else "—")
        lines.append("| " + head + " | " + " | ".join(cells) + " |")
    lines.append("")
    return lines

DESC = {
    "A": "纯向量",
    "B": "向量 + BM25（RRF）",
    "C": "B + 重排",
    "D": "C + query 改写（规则扩展）",
}
SECTION6_DEFAULT = ROOT / "docs" / "eval_report_section6.md"


def _faith_cell(m) -> str:
    if m.faithfulness is not None:
        return f"{m.faithfulness:.4f}"
    note = m.faithfulness_note or ""
    if "未配置 LLM_API_KEY" in note:
        return "未测（无可用 LLM_API_KEY）"
    if "LLM_FAITHFULNESS_ENABLED=false" in note:
        return "未测（忠实度判官关闭）"
    return "未测（未产生）"


def render_markdown(
    report,
    ocr_accuracy: dict | None = None,
    notes: str = "",
    section6: str = "",
    judge_info: str = "",
) -> str:
    lines = [
        "# 评测报告",
        "",
        f"评测集：`{report.eval_set}` ｜ 生成时间：{report.generated_at}",
        "",
        "## 1. A/B/C/D 对照指标",
        "",
        "| 配置 | 说明 | Recall@5 | Recall@20 | 拒答准确率 | 误拒率 | 忠实度 | 检索 P95(ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for m in report.metrics:
        lines.append(
            f"| {m.config} | {DESC.get(m.config, '')} | {m.recall_at_5:.4f} | "
            f"{m.recall_at_20:.4f} | {m.refusal_accuracy:.4f} | "
            f"{f'{m.false_refusal_rate:.4f}' if m.false_refusal_rate is not None else '—'} | "
            f"{_faith_cell(m)} | {m.p95_latency_ms:.2f} |"
        )
    judge_flag = any(m.generation_quality.get("refusal_judge_used") for m in report.metrics)
    judge_state = (
        f"已启用 LLM 无依据判官兜底（双向复核{('；服务 ' + judge_info) if judge_info else ''}）"
        if judge_flag
        else "未启用（无 LLM_API_KEY 或 LLM_JUDGE_ENABLED=false），仅按标定阈值判定"
    )
    lines += ["", f"> 拒答判官状态：{judge_state}。"]
    lines += [
        "",
        "> 口径：Recall@5 为最终 top5 命中率；Recall@20 为检索候选池（A=纯向量 top20，其余=RRF 融合 top20）命中率；"
        "拒答准确率为应拒答题中被判拒答的比例（A/B 用向量余弦阈值，C/D 用 top1 重排分阈值）；"
        "P95 为单题检索耗时。忠实度需 LLM 判官或人工抽样，未配置 LLM 时不填假数。",
        "",
    ]

    lines += [
        "## 2. 分题型 Recall@5",
        "",
        "| 配置 | " + " | ".join(sorted({t for m in report.metrics for t in m.recall_by_type})) + " |",
        "|---|" + "---|" * len({t for m in report.metrics for t in m.recall_by_type}),
    ]
    types = sorted({t for m in report.metrics for t in m.recall_by_type})
    for m in report.metrics:
        lines.append(
            "| " + m.config + " | " + " | ".join(f"{m.recall_by_type.get(t, 0.0):.4f}" for t in types) + " |"
        )
    lines.append("")
    lines += _render_subsets(report.metrics)

    lines += ["## 3. 坏例归类", ""]
    for m in report.metrics:
        cats = Counter(bc.get("category", "未分类") for bc in m.badcases)
        lines.append(f"### 配置 {m.config}（{len(m.badcases)} 条坏例）")
        if not m.badcases:
            lines.append("- 无")
        else:
            lines.append("分类计数：" + "；".join(f"{k} {v}" for k, v in cats.most_common()))
            lines.append("")
            for bc in m.badcases[:15]:
                extra = f" judge={bc.get('judge_verdict')}" if bc.get("judge_verdict") else ""
                lines.append(
                    f"- `{bc.get('id')}` [{bc.get('type')}] {bc.get('category')}（判据 {bc.get('signal', 'vector')}={bc.get('confidence')}{extra}）"
                )
        lines.append("")

    if ocr_accuracy:
        lines += ["## 4. OCR 抽样字符准确率", ""]
        lines.append(f"- 来源：`{ocr_accuracy.get('source_doc')}`，退化方式：{ocr_accuracy.get('degradation')}")
        for p in ocr_accuracy.get("pages", []):
            lines.append(
                f"- 第 {p['page']} 页：CER={p['cer']:.4f}，字符准确率={p['char_accuracy']:.2%}，置信度={p['avg_confidence']}"
            )
        lines.append(f"- **平均字符准确率：{ocr_accuracy.get('avg_char_accuracy', 0):.2%}**")
        lines.append("")

    if notes:
        lines += ["## 5. 说明与改进记录", "", notes, ""]
    if section6.strip():
        lines += [section6.strip(), ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="A,B,C,D")
    ap.add_argument("--eval-set", default="", help="评测集 JSON 路径（默认 data/eval/eval_set.json）")
    ap.add_argument("--out", default=str(ROOT / "docs" / "eval_report.md"))
    ap.add_argument("--section6", default=str(SECTION6_DEFAULT))
    args = ap.parse_args()
    s = get_settings()
    if s.llm_api_key and (s.llm_judge_enabled or s.llm_faithfulness_enabled):
        ok, detail = LLMClient().ping(timeout=60.0)
        if not ok:
            raise SystemExit(f"LLM 服务预检失败，终止评测以免产出降级混杂指标：{detail}")
        print(f"LLM 预检通过：provider={s.llm_provider} model={s.llm_model}")
    eval_path = Path(args.eval_set) if args.eval_set else (s.eval_dir / "eval_set.json")
    items = load_eval_set(eval_path)
    eval_label = f"{eval_path.name}（n={len(items)}，提示词 {PROMPT_VERSION}）"
    report = evaluate(
        HybridRetriever(),
        items,
        configs=[c.strip() for c in args.configs.split(",") if c.strip()],
        eval_set_name=eval_label,
    )
    ocr_path = ROOT / "data" / "processed" / "ocr_accuracy.json"
    ocr_acc = None
    if ocr_path.exists():
        import json

        ocr_acc = json.loads(ocr_path.read_text(encoding="utf-8"))
    section6 = ""
    sec_path = Path(args.section6)
    if sec_path.exists():
        section6 = sec_path.read_text(encoding="utf-8")

    by_cfg = {m.config: m for m in report.metrics}
    d_note = ""
    if "C" in by_cfg and "D" in by_cfg:
        c5, d5 = by_cfg["C"].recall_at_5, by_cfg["D"].recall_at_5
        trend = (
            f"略高于 C（{d5:.4f} vs {c5:.4f}）"
            if d5 > c5
            else (f"低于 C（{d5:.4f} vs {c5:.4f}）" if d5 < c5 else f"与 C 持平（{d5:.4f}）")
        )
        d_note = f"实测 Recall@5 {trend}，增益有限，默认不启用，仅作可选增量（`use_rewrite` 或 `config=D`）。"

    judge_on = any(m.generation_quality.get("refusal_judge_used") for m in report.metrics)
    if judge_on:
        stats = "；".join(
            f"{m.config}：调用 {m.generation_quality.get('judge_calls', 0)} 次"
            f"（unknown {m.generation_quality.get('judge_unknown', 0)}，"
            f"救回 {m.generation_quality.get('judge_rescues', 0)}，"
            f"拦截 {m.generation_quality.get('judge_blocks', 0)}）"
            for m in report.metrics
        )
        judge_line = (
            f"- 拒答判官：已启用 LLM 无依据判官双向兜底（provider=`{s.llm_provider}`，model=`{s.llm_model}`）；"
            f"表中拒答准确率与误拒率为「阈值 + 判官」联合口径，判官超时/异常自动回退阈值。判官调用：{stats}。\n"
        )
    else:
        judge_line = "- 拒答判官：本次未启用（无可用 `LLM_API_KEY` 或 `LLM_JUDGE_ENABLED=false`），表中拒答指标为纯阈值口径。\n"

    faith_measured = [m for m in report.metrics if m.faithfulness is not None]
    if faith_measured:
        parts = "；".join(
            f"{m.config} 忠实度 {m.faithfulness:.4f}（抽样 {m.generation_quality.get('faithfulness_sampled', 0)} 条，"
            f"判官成功 {m.generation_quality.get('faithfulness_judged', 0)} 条，"
            f"生成异常 {m.generation_quality.get('llm_generate_errors', 0)}，"
            f"判官异常 {m.generation_quality.get('judge_errors', 0)}）"
            for m in faith_measured
        )
        faith_line = (
            f"- 忠实度：LLM 判官已实测（{parts}），明细见 `data/eval/faithfulness_details_<cfg>.json`；"
            "生成与判官同源模型存在自评偏宽风险，独立人工核对见 `docs/faithfulness_sample30.md`。\n"
        )
    else:
        faith_line = (
            "- 忠实度：本次未产生实测值，不填假数；原因见各配置 `faithfulness_note`，人工抽样核对见 `docs/faithfulness_sample30.md`。\n"
        )

    n_samples = report.metrics[0].sample_count if report.metrics else len(items)
    latency_line = (
        f"- 延迟：表中 P95 为单题检索耗时，含首题冷启动（加载 embedding/重排模型，{n_samples} 题中 1 题被抬高）；"
        "热态稳态见 `logs/benchmark_c1.json`（单并发 P50 328ms / P95 349ms，早期基线）与 `logs/benchmark_c4.json`（4 并发 P95 1193ms，早期基线）。"
    )
    if judge_on and s.llm_provider == "local":
        latency_line += "本次评测同时运行本地 LLM，重排器与 LLM 共用 GPU 显存，C/D 的 P95 含显存竞争开销，不代表纯检索延迟。"
    n_non = sum(1 for i in items if not i["should_refuse"])
    n_ref = sum(1 for i in items if i["should_refuse"])
    notes = (
        f"- 评测集版本：本次使用 `{eval_path.name}`（共 {len(items)} 条：非拒答 {n_non} 条、应拒答 {n_ref} 条）；"
        f"提示词版本 `{PROMPT_VERSION}`，判官与生成模型 `{s.llm_provider}/{s.llm_model}`。若 `colloquial` 子集非空，2.1 节给出核心集/口语子集独立指标。\n"
        f"- 拒答阈值由 `scripts/calibrate_threshold.py` 在 **v1 75 条**评测集上扫描标定（约束：非拒答题误拒率 ≤ 5%，本次未在 v2 上重新标定）："
        f"A/B 用向量余弦阈值 `REFUSE_SCORE_THRESHOLD={s.refuse_score_threshold}`，"
        f"C/D 用 top1 重排分阈值 `REFUSE_RERANK_THRESHOLD={s.refuse_rerank_threshold}`。"
        "两类判据量纲不同，不可混用；重排分对「应拒答」区分度明显优于余弦（余弦分布集中在 0.45–0.87，重叠严重）。\n"
        "- 重排模型：默认 `BAAI/bge-reranker-base`（PyTorch，中文短查询排序明显优于 ONNX 小模型）；"
        "早期用 ONNX int8 `mmarco-mMiniLMv2-L12-H384-v1` 时 C 配置 Recall@5 仅 0.9333，且「记分周期多长？」这类短查询 top1 排错。\n"
        f"- 配置 D：不依赖外部 LLM 的确定性规则改写（简称/部令号扩展），见 `app/retrieval/query_rewrite.py`；{d_note}\n"
        + judge_line
        + faith_line
        + "- 跨页表格：PDF 表格按框线抽取并与续页（`（续）` 标记 / 页末-页首特征、同表号同表头）合并为同一 `table_id` 的逻辑表；超长表按行组切块并重复表名表头，记录真实页码区间。\n"
        + latency_line
        + "\n- 表格题坏例需对照 `data/processed/parse_samples.json` 的表格还原样例核对是否属于表格解析错。\n"
        "- 主表与 §6 基线关系：§6 为 2026-12-25 旧 558 块索引、提示词 v1.0、未开拒答判官的冻结补测；本次主表为当前索引、当前评测集与当前提示词/判官口径，多处基线不同，不可直接逐项对比（此前 1396 块 + v1.0 的 75 条主表已备份在 `data/eval/backups/`）。\n"
        "- gold 选取原则：gold_chunk_ids 由原文依据锚点定位（非按检索排名挑选）；v2 既有探针与 v1 冻结基线分别存档于 `data/eval/eval_set_v1.json`，逐题预测见 `data/eval/predictions_<cfg>.json`。\n"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        backup_dir = ROOT / "data" / "eval" / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = backup_dir / f"{out.stem}_{ts}.md"
        shutil.copy2(out, backup)
        print(f"已备份旧报告到 {backup}")

    judge_info = f"{s.llm_provider}/{s.llm_model}" if judge_on else ""
    md = render_markdown(report, ocr_acc, notes, section6=section6, judge_info=judge_info)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"已写入 {out}")


if __name__ == "__main__":
    main()
