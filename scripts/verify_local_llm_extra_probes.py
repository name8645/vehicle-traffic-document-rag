# -*- coding: utf-8 -*-
"""本地 LLM 补测：完整原文忠实度判官 + 引用卡片截断统计 + 零话题多轮追问探针。

与 verify_local_llm_functional.py 配套：
- 从 data/processed/chunks.jsonl 读取完整 chunk 正文作为判官证据（不用 240 字 excerpt，不加载向量模型占显存）。
- 结果写入 data/eval/local_llm_extra_probes.json。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.schemas import Chunk, RetrievedHit  # noqa: E402
from app.generation.judge import LLMJudges  # noqa: E402

BASE = "http://127.0.0.1:8000"
OUT = ROOT / "data" / "eval" / "local_llm_extra_probes.json"


def load_chunk_map() -> dict[str, dict]:
    mp: dict[str, dict] = {}
    p = ROOT / "data" / "processed" / "chunks.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            mp[d["chunk_id"]] = d
    return mp


def build_full_hits(citations: list[dict], chunk_map: dict[str, dict]) -> list[RetrievedHit]:
    hits: list[RetrievedHit] = []
    for c in citations:
        cid = c["chunk_id"]
        raw = chunk_map.get(cid)
        if raw is not None:
            content = raw["content"]
            tpath = raw.get("title_path") or []
            ctype = raw.get("type") or "text"
        else:
            content = c.get("excerpt", "")
            tpath = []
            ctype = "scan" if c.get("kind") == "ocr" else "text"
        chunk = Chunk(
            chunk_id=cid, doc_id=c.get("doc_id", ""), title=c.get("title", ""),
            title_path=tpath, page=int(c.get("page") or 1), type=ctype if ctype in ("text", "scan", "table", "web") else "text",
            content=content, source_url=c.get("source_url", ""), kind=c.get("kind", "text"),
        )
        hits.append(RetrievedHit(chunk=chunk, score=1.0, rank=len(hits) + 1))
    return hits


def main() -> int:
    chunk_map = load_chunk_map()
    judges = LLMJudges()
    out: dict = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "judge_model": "local/qwen3.5-9b", "faithfulness": [], "probes": {}}

    cases = [
        ("B1_single_hop", "/chat", "机动车驾驶证有效期分为哪几种？"),
        ("B3_multi_hop", "/chat", "记分周期多长、满分多少分？一个记分周期内累积记分满12分后应当参加多长时间的学习？"),
        ("B4_table", "/chat", "北京市准驾车型及代号表中，代号 A1 对应的准驾车型和准驾车辆是什么？"),
        ("B5_scan_ocr_kb", "/chat", "当事人对道路交通事故认定有异议的，可以自道路交通事故认定书送达之日起多少日内提出书面复核申请？"),
        ("B9_drink_penalty", "/chat", "饮酒后驾驶机动车的处罚是什么？"),
        ("C1_simple_tool_call", "/agent/chat", "机动车驾驶证有效期分为哪几种？"),
        ("C2_compare_tools", "/agent/chat", "驾驶机动车闯红灯和驾驶未悬挂机动车号牌的机动车上道路行驶分别一次记几分？请对比。"),
    ]
    with httpx.Client(timeout=240) as client:
        for name, path, q in cases:
            t0 = time.perf_counter()
            r = client.post(f"{BASE}{path}", json={"query": q, "mode": "json", "config": "D", "top_k": 5})
            wall = round(time.perf_counter() - t0, 3)
            d = r.json()
            ans = d.get("answer") or ""
            cits = d.get("citations") or []
            full_hits = build_full_hits(cits, chunk_map)
            fv = judges.faithfulness(q, ans, full_hits) if not d.get("refused") else None
            full_lens = []
            for c in cits:
                raw = chunk_map.get(c["chunk_id"])
                full_lens.append(len(raw["content"]) if raw else len(c.get("excerpt", "")))
            rec = {
                "name": name, "endpoint": path, "wall_s": wall, "refused": d.get("refused"),
                "answer_len_chars": len(ans), "citations_count": len(cits),
                "cited_full_len_gt240_ratio": round(sum(1 for n in full_lens if n > 240) / len(full_lens), 4) if full_lens else None,
                "cited_full_lens": full_lens,
                "answer": ans,
                "faithfulness": (
                    {"score": fv.score, "relevance": fv.relevance, "completeness": fv.completeness,
                     "unsupported_claims": fv.unsupported_claims, "error": fv.error}
                    if fv is not None else None
                ),
            }
            out["faithfulness"].append(rec)
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[faith] {name}: score={rec['faithfulness'] and rec['faithfulness']['score']} wall={wall}s", flush=True)

        # 拒答时仍返回引用条数核查（取库内拒答题）
        r_ref = client.post(f"{BASE}/chat", json={"query": "深圳市电动自行车登记上牌需要哪些材料？", "mode": "json", "config": "D"}).json()
        out["probes"]["refusal_returns_citations"] = {
            "refused": r_ref.get("refused"), "citations_returned": len(r_ref.get("citations") or []),
            "note": "拒答响应仍携带检索到的 N 条引用，前端若不加区分展示会让用户误以为模型引用了这些条款",
        }

        # 零话题指代追问探针：第1轮聊驾驶证有效期，第2轮只发无领域词的「那它呢？再具体说说。」
        q2 = "那它呢？再具体说说。"
        t0 = time.perf_counter()
        r1 = client.post(f"{BASE}/agent/chat", json={"query": "机动车驾驶证有效期分为哪几种？", "mode": "json"}).json()
        r2 = client.post(f"{BASE}/agent/chat", json={"query": q2, "mode": "json"}).json()
        r2_chat = client.post(f"{BASE}/chat", json={"query": q2, "mode": "json"}).json()
        out["probes"]["zero_context_anaphora"] = {
            "turn1_query": "机动车驾驶证有效期分为哪几种？",
            "turn2_query": q2,
            "schema_fact": "ChatRequest 仅有 query/top_k/mode/config/use_rewrite/city/attachment_ids，无 session_id 或 messages/history 字段",
            "agent_turn2": {
                "refused": r2.get("refused"), "answer": (r2.get("answer") or "")[:600],
                "retrieved_titles": [c.get("title") for c in (r2.get("citations") or [])[:5]],
            },
            "chat_turn2": {
                "refused": r2_chat.get("refused"), "answer": (r2_chat.get("answer") or "")[:600],
                "retrieved_titles": [c.get("title") for c in (r2_chat.get("citations") or [])[:5]],
            },
            "wall_s": round(time.perf_counter() - t0, 3),
        }
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    scores = [x["faithfulness"]["score"] for x in out["faithfulness"] if x.get("faithfulness") and x["faithfulness"].get("score") is not None]
    print("faith scores:", scores, "mean=", round(sum(scores) / len(scores), 4) if scores else None, flush=True)
    print("zero context anaphora:", json.dumps(out["probes"]["zero_context_anaphora"], ensure_ascii=False)[:600], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
