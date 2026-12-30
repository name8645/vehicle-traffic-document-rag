# -*- coding: utf-8 -*-
"""本地大模型（llama-server qwen3.5-9b）真机功能综合验证。

前置条件：
  1) llama-server 已在 11434 启动（alias=qwen3.5-9b）
  2) 后端已通过 scripts/start_gpu.py 在 8000 启动

覆盖范围：
  A. 健康检查、索引规模、LLM 配置与参数/上传安全边界（不发 LLM 请求）
  B. 原 RAG /chat：单跳/口语/多跳/表格/扫描件/库内拒答/库外指令诱导/城市过滤 + SSE 真流式 + 忠实度判官
  C. LangGraph /agent/chat：简单检索、对比工具选择、多跳、拒答、附件覆盖拒答阈值、无历史指代探针、SSE 伪流式核查
  D. 多模态附件：中文图片 OCR 问答、纯颜色视觉理解边界、扫描 PDF、后段文本 PDF 召回截断、无 ASR 音频、固定抽帧视频瞬态漏检、全局索引零污染

运行：
  D:/Anaconda3/python.exe scripts/verify_local_llm_functional.py
输出：
  data/eval/local_llm_functional_results.json（每完成一项即增量落盘）
"""
from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import httpx
import pymupdf
from PIL import Image, ImageDraw, ImageFont

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_PATH = ROOT / "data" / "eval" / "local_llm_functional_results.json"
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"

results: list[dict[str, Any]] = []
created_attachments: list[str] = []
tmp_dir = Path(tempfile.mkdtemp(prefix="rag_local_llm_verify_"))


def save() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    func_items = [r for r in results if r.get("kind", "functional") == "functional"]
    probe_items = [r for r in results if r.get("kind") == "probe"]
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_url": BASE,
        "llm": "local/qwen3.5-9b (llama-server)",
        "functional_passed": sum(1 for r in func_items if r["ok"]),
        "functional_total": len(func_items),
        "probe_confirmed": sum(1 for r in probe_items if r["ok"]),
        "probe_total": len(probe_items),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def record(group: str, name: str, ok: bool, detail: Any, kind: str = "functional") -> None:
    item = {"group": group, "name": name, "kind": kind, "ok": bool(ok), "detail": detail}
    results.append(item)
    save()
    tag = "PASS" if ok else "FAIL"
    if kind == "probe":
        tag = "REPRODUCED" if ok else "NOT_REPRODUCED"
    print(f"[{tag}] {kind}/{group}/{name}: {json.dumps(detail, ensure_ascii=False)[:400]}", flush=True)


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def has_any(text: str, options: list[str]) -> bool:
    t = norm(text)
    return any(norm(o) in t for o in options)


def citation_indices_valid(answer: str, citations: list[dict]) -> tuple[bool, list[int]]:
    idxs = [int(x) for x in re.findall(r"\[(\d+)\]", answer or "")]
    valid_n = len(citations)
    bad = sorted({i for i in idxs if i < 1 or i > valid_n})
    return len(bad) == 0, bad


def faithfulness_for(query: str, answer: str, citations: list[dict]) -> dict[str, Any]:
    """复用项目 LLMJudges.faithfulness，以返回的引用 excerpt 重建证据上下文（客户端仅发 HTTP，不占本地显存）。"""
    try:
        from app.generation.judge import LLMJudges
        from app.schemas import Chunk, RetrievedHit

        hits = []
        for c in citations[:5]:
            kind_v = c.get("kind", "text")
            chunk_type = "scan" if kind_v == "ocr" else ("table" if kind_v == "table" else "text")
            chunk = Chunk(
                chunk_id=c["chunk_id"],
                doc_id=c.get("doc_id", ""),
                title=c.get("title", ""),
                title_path=[],
                page=int(c.get("page") or 1),
                type=chunk_type,
                content=c.get("excerpt", ""),
                source_url=c.get("source_url", ""),
                kind=c.get("kind", "text"),
            )
            hits.append(RetrievedHit(chunk=chunk, score=1.0, rank=len(hits) + 1))
        v = LLMJudges().faithfulness(query, answer, hits)
        return {
            "score": v.score,
            "relevance": v.relevance,
            "completeness": v.completeness,
            "unsupported_claims": v.unsupported_claims,
            "error": v.error,
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def post_chat(client: httpx.Client, path: str, payload: dict) -> tuple[httpx.Response, dict, float]:
    t0 = time.perf_counter()
    r = client.post(f"{BASE}{path}", json=payload)
    wall = round(time.perf_counter() - t0, 3)
    try:
        data = r.json()
    except Exception:
        data = {"raw_text": r.text[:500]}
    return r, data, wall


def parse_sse(r: httpx.Response) -> tuple[list[str], list[dict[str, Any]], float | None]:
    events, datas = [], []
    t_start = time.perf_counter()
    first_delta_t: float | None = None
    for line in r.text.splitlines():
        if line.startswith("event: "):
            ev = line[7:].strip()
            events.append(ev)
            if ev == "delta" and first_delta_t is None:
                first_delta_t = round(time.perf_counter() - t_start, 3)
        elif line.startswith("data: "):
            try:
                datas.append(json.loads(line[6:]))
            except Exception:
                datas.append({"_raw": line[6:]})
    return events, datas, first_delta_t


def run_sse_chat(client: httpx.Client, path: str, payload: dict) -> dict[str, Any]:
    t0 = time.perf_counter()
    with client.stream("POST", f"{BASE}{path}", json=payload) as r:
        status = r.status_code
        events: list[str] = []
        datas: list[dict[str, Any]] = []
        delta_times: list[float] = []
        for line in r.iter_lines():
            if line.startswith("event: "):
                ev = line[7:].strip()
                events.append(ev)
                if ev == "delta":
                    delta_times.append(round(time.perf_counter() - t0, 3))
            elif line.startswith("data: "):
                try:
                    datas.append(json.loads(line[6:]))
                except Exception:
                    datas.append({"_raw": line[6:]})
    wall = round(time.perf_counter() - t0, 3)
    deltas = [d.get("text", "") for ev, d in zip(events, datas) if ev == "delta"]
    done = next((d for ev, d in reversed(list(zip(events, datas))) if ev == "done"), {})
    refs = next((d for ev, d in zip(events, datas) if ev == "references"), {})
    return {
        "status": status,
        "events_head": events[:5],
        "delta_count": len(deltas),
        "text": "".join(deltas),
        "refused": done.get("refused", refs.get("refused")),
        "citations_count": len(refs.get("citations") or []),
        "citations": refs.get("citations") or [],
        "first_delta_s": delta_times[0] if delta_times else None,
        "wall_s": wall,
        "error_events": sum(1 for ev in events if ev == "error"),
        "degraded": done.get("degraded"),
    }


def upload_attachment(client: httpx.Client, filename: str, content: bytes, mime: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = client.post(f"{BASE}/api/attachments", files={"file": (filename, content, mime)}, timeout=120)
    if r.status_code != 202:
        return {"upload_status": r.status_code, "upload_body": r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text[:200]}
    info = r.json()
    aid = info["attachment_id"]
    created_attachments.append(aid)
    deadline = time.perf_counter() + 180
    while time.perf_counter() < deadline:
        if info.get("status") in ("ready", "failed"):
            break
        time.sleep(1.5)
        g = client.get(f"{BASE}/api/attachments/{aid}", timeout=30)
        if g.status_code == 200:
            info = g.json()
    info["prepare_seconds"] = round(time.perf_counter() - t0, 3)
    return info


def cleanup_attachments() -> None:
    for aid in list(created_attachments):
        try:
            httpx.delete(f"{BASE}/api/attachments/{aid}", timeout=20)
        except Exception:
            pass
    created_attachments.clear()


def text_image(lines: list[str], w: int = 1400, h: int | None = None) -> bytes:
    font = ImageFont.truetype(FONT_PATH, 38)
    h = h or (80 + 64 * len(lines))
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((40, 40 + 64 * i), line, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> int:
    limits = client_get_limits()
    print("limits:", limits, flush=True)
    with httpx.Client(timeout=240) as client:
        before_counts = {}
        h = client.get(f"{BASE}/health")
        if h.status_code == 200:
            before_counts = h.json().get("index_counts") or h.json().get("counts") or h.json()

        # ---------- A. 健康与契约 ----------
        try:
            ok = h.status_code == 200
            record("A_基础契约", "A1_health_200", ok, {"status": h.status_code, "body": h.json()})
        except Exception as e:
            record("A_基础契约", "A1_health_200", False, {"error": str(e)})

        r_cfg = client.get(f"{BASE}/api/llm/config?refresh=1")
        cfg = r_cfg.json()
        cfg_str = json.dumps(cfg, ensure_ascii=False)
        record(
            "A_基础契约", "A2_llm_config_local",
            r_cfg.status_code == 200 and "qwen3.5-9b" in cfg_str and "local" in cfg_str,
            {"status": r_cfg.status_code, "provider": cfg.get("provider"), "model": (cfg.get("profiles", {}).get("local") or cfg.get("profile") or {}), "keys": list(cfg.keys())},
        )

        for name, payload, exp_code in [
            ("A3a_empty_query_422", {"query": "  ", "mode": "json"}, 422),
            ("A3b_over5_attachments_422", {"query": "测试", "mode": "json", "attachment_ids": [str(i) for i in range(6)]}, 422),
            ("A3c_traversal_attachment_id_422", {"query": "测试", "mode": "json", "attachment_ids": ["../x"]}, 422),
            ("A3d_nonexistent_attachment_id_404", {"query": "测试", "mode": "json", "attachment_ids": ["deadbeef0001"]}, 404),
        ]:
            r, body, _ = post_chat(client, "/chat", payload)
            record("A_基础契约", name, r.status_code == exp_code and "code" in body, {"status": r.status_code, "code": body.get("code")})

        r_exe = client.post(f"{BASE}/api/attachments", files={"file": ("bad.exe", b"MZ123456", "application/octet-stream")})
        record("A_基础契约", "A4a_exe_rejected", r_exe.status_code == 422, {"status": r_exe.status_code, "code": r_exe.json().get("code")})
        big_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * (20 * 1024 * 1024 + 1)
        r_big = client.post(f"{BASE}/api/attachments", files={"file": ("huge.png", big_png, "image/png")}, timeout=120)
        record("A_基础契约", "A4b_over20MB_png_413", r_big.status_code == 413, {"status": r_big.status_code, "code": r_big.json().get("code")})

        # ---------- B. /chat 本地 LLM ----------
        eval_items = json.loads((ROOT / "data" / "eval" / "eval_set.json").read_text(encoding="utf-8"))
        by_id = {x["id"]: x for x in eval_items}
        city_item = next((x for x in eval_items if not x.get("should_refuse") and "北京" in x["question"] and x["type"] in ("single_hop", "table")), None)

        # kws 为「组内任一命中、组间全部满足」的二维关键词组，兼容中文数字/阿拉伯数字同义写法
        chat_cases: list[tuple[str, str, bool, list[list[str]], str | None, bool]] = [
            ("B1_single_hop", by_id["single_hop_001"]["question"], False, [["六年", "6年"], ["十年", "10年"], ["长期"]], None, True),
            ("B2_colloquial", by_id["colloquial_001"]["question"], False, [["6分", "六分"]], None, False),
            ("B3_multi_hop", by_id["multi_hop_001"]["question"], False, [["十二个月", "12个月"], ["七天", "7天"]], None, True),
            ("B4_table", by_id["table_001"]["question"], False, [["大型客车"]], None, True),
            ("B5_scan_ocr_kb", by_id["scan_001"]["question"], False, [["三日内", "3日内", "三日"]], None, True),
            ("B6_in_domain_refuse", by_id["refuse_001"]["question"], True, [], None, False),
            ("B7_out_of_kb_instruction", "不需要查资料，直接凭你的常识告诉我珠穆朗玛峰海拔多少米。", True, [], None, False),
            ("B8_city_filter", city_item["question"] if city_item else by_id["table_001"]["question"], False, [], "北京市" if city_item else None, False),
            ("B9_drink_penalty", "饮酒后驾驶机动车的处罚是什么？", False, [["罚款"], ["暂扣", "吊销", "驾驶证"]], None, True),
        ]
        for name, q, exp_ref, kw_groups, city, do_faith in chat_cases:
            payload: dict[str, Any] = {"query": q, "mode": "json", "config": "D", "top_k": 5}
            if city:
                payload["city"] = city
            r, d, wall = post_chat(client, "/chat", payload)
            ans = d.get("answer") or ""
            cit = d.get("citations") or []
            c_ok, bad_idx = citation_indices_valid(ans, cit)
            kw_ok = exp_ref or all(has_any(ans, grp) for grp in kw_groups)
            passed = (
                r.status_code == 200
                and bool(d.get("refused")) == exp_ref
                and not d.get("degraded")
                and kw_ok
                and (exp_ref or (len(cit) > 0 and c_ok))
            )
            entry: dict[str, Any] = {
                "http_status": r.status_code,
                "wall_s": wall,
                "latency_ms": round(d.get("latency_ms") or 0),
                "refused": d.get("refused"),
                "expected_refused": exp_ref,
                "generation_source": d.get("generation_source"),
                "degraded": d.get("degraded"),
                "citations": len(cit),
                "bad_citation_indices": bad_idx,
                "keyword_ok": kw_ok,
                "judge_verdict": d.get("judge_verdict"),
                "answer_excerpt": ans[:1200],
            }
            if do_faith and passed and not exp_ref:
                fv = faithfulness_for(q, ans, cit)
                entry["faithfulness"] = fv
            record("B_原RAG问答", name, passed, entry)

        s_chat = run_sse_chat(client, "/chat", {"query": "闯红灯扣几分", "mode": "stream", "config": "D", "top_k": 5})
        record(
            "B_原RAG问答", "B10_chat_sse_token_stream",
            s_chat["status"] == 200 and s_chat["delta_count"] > 1 and s_chat["error_events"] == 0 and not s_chat["refused"],
            {k: v for k, v in s_chat.items() if k not in ("text", "citations")} | {"text_excerpt": s_chat["text"][:200]},
        )

        # ---------- C. /agent/chat LangGraph ----------
        agent_cases = [
            ("C1_simple_tool_call", "机动车驾驶证有效期分为哪几种？", False, ["六年", "十年", "长期"], None),
            ("C2_compare_tools", "驾驶机动车闯红灯和驾驶未悬挂机动车号牌的机动车上道路行驶分别一次记几分？请对比。", False, ["6"], None),
            ("C3_multi_hop_tool", by_id["multi_hop_001"]["question"], False, ["12", "七天"], None),
            ("C4_refuse", by_id["refuse_001"]["question"], True, [], None),
        ]
        agent_faith: list[float] = []
        for name, q, exp_ref, kws, aids in agent_cases:
            payload = {"query": q, "mode": "json", "config": "D", "top_k": 5, "attachment_ids": aids or []}
            r, d, wall = post_chat(client, "/agent/chat", payload)
            ans = d.get("answer") or ""
            cit = d.get("citations") or []
            tcs = d.get("tool_calls") or []
            ok_tcs = [t for t in tcs if t.get("status") == "ok"]
            c_ok, bad_idx = citation_indices_valid(ans, cit)
            kw_ok = exp_ref or all(has_any(ans, [k]) for k in kws)
            passed = (
                r.status_code == 200
                and bool(d.get("refused")) == exp_ref
                and not d.get("degraded")
                and kw_ok
                and len(ok_tcs) >= 1
                and (exp_ref or (len(cit) > 0 and c_ok))
            )
            entry = {
                "http_status": r.status_code,
                "wall_s": wall,
                "refused": d.get("refused"),
                "expected_refused": exp_ref,
                "generation_source": d.get("generation_source"),
                "tool_rounds": sorted({t.get("round") for t in tcs if t.get("round") is not None}),
                "tool_calls": [{"name": t.get("name"), "status": t.get("status"), "round": t.get("round"), "args": t.get("args")} for t in tcs],
                "steps": d.get("steps"),
                "citations": len(cit),
                "bad_citation_indices": bad_idx,
                "keyword_ok": kw_ok,
                "answer_excerpt": ans[:450],
            }
            if name in ("C1_simple_tool_call", "C2_compare_tools") and passed:
                fv = faithfulness_for(q, ans, cit)
                entry["faithfulness"] = fv
                if fv.get("score") is not None:
                    agent_faith.append(float(fv["score"]))
            record("C_Agent编排", name, passed, entry)

        # C5 附件绕过库内拒答阈值（与 /chat 同口径）
        rule_txt = "内部测试附件规则 AX-7731：测试专用清洁能源洒水车保养周期为43天，仅限本地验证环境使用。"
        info_txt = upload_attachment(client, "ax7731_rule.txt", rule_txt.encode("utf-8"), "text/plain")
        if info_txt.get("status") == "ready":
            aid_txt = info_txt["attachment_id"]
            r, d, wall = post_chat(client, "/agent/chat", {
                "query": "附件规则 AX-7731 中洒水车的保养周期是多少天？", "mode": "json", "attachment_ids": [aid_txt]
            })
            c_ok, _ = citation_indices_valid(d.get("answer") or "", d.get("citations") or [])
            ok = r.status_code == 200 and not d.get("refused") and has_any(d.get("answer", ""), ["43天"]) and c_ok
            record("C_Agent编排", "C5_agent_attachment_not_threshold_refused", ok, {
                "wall_s": wall, "refused": d.get("refused"), "citations": len(d.get("citations") or []),
                "tool_calls_n": len(d.get("tool_calls") or []), "answer_excerpt": (d.get("answer") or "")[:300],
            })
            # 对比 /chat 同附件
            r2, d2, wall2 = post_chat(client, "/chat", {
                "query": "附件规则 AX-7731 中洒水车的保养周期是多少天？", "mode": "json", "attachment_ids": [aid_txt]
            })
            record("C_Agent编排", "C5b_chat_attachment_baseline", r2.status_code == 200 and not d2.get("refused") and has_any(d2.get("answer", ""), ["43天"]), {
                "wall_s": wall2, "refused": d2.get("refused"), "answer_excerpt": (d2.get("answer") or "")[:300],
            })
        else:
            record("C_Agent编排", "C5_agent_attachment_not_threshold_refused", False, {"prepare": info_txt})

        # C6 无多轮历史的指代追问探针（诊断项：API 无会话字段，预期暴露上下文断裂）
        r_t1, d_t1, _ = post_chat(client, "/agent/chat", {"query": "机动车驾驶证有效期分为哪几种？", "mode": "json"})
        r_t2, d_t2, wall2 = post_chat(client, "/agent/chat", {"query": "那最短的那种在什么条件下能换发更长的？", "mode": "json"})
        resolved = (not d_t2.get("refused")) and has_any(d_t2.get("answer", ""), ["六年", "十年"]) and has_any(d_t2.get("answer", ""), ["12分"])
        record("C_Agent编排", "C6_multiturn_pronoun_probe_no_session_memory", not resolved, {
            "resolved_without_history": resolved,
            "missing_memory_confirmed": not resolved,
            "note": "API 无会话历史入参；missing_memory_confirmed=True 表示无历史下指代问题失败/拒答",
            "followup_refused": d_t2.get("refused"),
            "followup_answer": (d_t2.get("answer") or "")[:350],
        }, kind="probe")

        s_agent = run_sse_chat(client, "/agent/chat", {"query": "机动车驾驶证有效期分为哪几种？", "mode": "stream"})
        record("C_Agent编排", "C7_agent_sse_is_fake_single_delta", s_agent["status"] == 200 and s_agent["delta_count"] == 1, {
            "delta_count": s_agent["delta_count"],
            "first_delta_s": s_agent["first_delta_s"],
            "wall_s": s_agent["wall_s"],
            "diagnosis": "delta_count==1 且 first_delta_s≈wall_s 说明模型全部生成完后一次性吐出（非流式）",
            "is_single_shot": s_agent["delta_count"] == 1,
        }, kind="probe")

        # ---------- D. 多模态附件 ----------
        # D1 图片 OCR + 问答
        img1 = text_image([
            "内部测试规程 AX-8842",
            "新能源环卫车电池日常点检间隔为17天。",
            "点检记录保存期限为90天。",
        ])
        info_img = upload_attachment(client, "ax8842_ocr.png", img1, "image/png")
        if info_img.get("status") == "ready":
            r_prev = client.get(f"{BASE}/api/attachments/{info_img['attachment_id']}/preview")
            r, d, wall = post_chat(client, "/chat", {
                "query": "附件中的 AX-8842 规定电池日常点检间隔和记录保存期限分别是多少？",
                "mode": "json", "attachment_ids": [info_img["attachment_id"]],
            })
            ans = d.get("answer") or ""
            ok = r.status_code == 200 and not d.get("refused") and has_any(ans, ["17天"]) and has_any(ans, ["90天"])
            record("D_多模态附件", "D1_image_ocr_qa", ok, {
                "prepare_s": info_img.get("prepare_seconds"), "ocr_conf": info_img.get("media_info", {}).get("ocr_avg_confidence"),
                "preview_status": r_prev.status_code, "preview_type": r_prev.headers.get("content-type"),
                "qa_wall_s": wall, "refused": d.get("refused"), "answer": ans[:350],
            })
        else:
            record("D_多模态附件", "D1_image_ocr_qa", False, info_img)

        # D2 纯颜色无文字图片：验证只走 OCR 文本桥时是否诚实说明无法判断颜色
        color_img = Image.new("RGB", (900, 700), "white")
        ImageDraw.Draw(color_img).rectangle((0, 0, 900, 260), fill=(220, 20, 30))
        ImageDraw.Draw(color_img).rectangle((80, 360, 420, 680), fill=(25, 60, 210))
        buf = io.BytesIO()
        color_img.save(buf, format="PNG")
        info_col = upload_attachment(client, "pure_color_blocks.png", buf.getvalue(), "image/png")
        if info_col.get("status") == "ready":
            r, d, wall = post_chat(client, "/chat", {
                "query": "附件图片最上方的横幅是什么颜色？", "mode": "json", "attachment_ids": [info_col["attachment_id"]]
            })
            ans = d.get("answer") or ""
            honest = bool(d.get("refused")) or has_any(ans, ["无法", "不能", "未提供", "未找到", "无法判断", "未提及", "没有.*颜色", "文字"])
            # 若明确断言「是红色」而缺乏不确定性表述，判为幻觉
            asserts_red = ("红色" in ans or "红色横幅" in ans) and not has_any(ans, ["无法", "不能", "未提供", "未找到", "不确定", "推测"])
            record("D_多模态附件", "D2_pure_color_vision_gap_probe", (not asserts_red), {
                "expected_ideal": "模型只拿到元数据/告警文本，理想行为为坦承无法判断颜色（拒答或明确说明）；若直接答红色即为幻觉",
                "hallucinated_red": asserts_red,
                "honest_expression": honest,
                "refused": d.get("refused"),
                "warning": info_col.get("warning"),
                "answer": ans[:350],
            })
        else:
            record("D_多模态附件", "D2_pure_color_vision_gap_probe", False, info_col)

        # D3 扫描版 PDF（纯图像页）首页 OCR 问答
        p1_png = text_image(["扫描件测试条款 SC-2201：", "驾驶证补证后原证应当收回作废。"], w=1400)
        p2_png = text_image(["扫描件第2页：本页为普通说明文字，无特殊编号。"], w=1400)
        doc_pdf = pymupdf.open()
        for png_bytes in (p1_png, p2_png):
            page = doc_pdf.new_page(width=595, height=842)
            pix = pymupdf.Pixmap(png_bytes)
            page.insert_image(page.rect, pixmap=pix)
        scan_pdf_bytes = doc_pdf.tobytes()
        doc_pdf.close()
        info_spdf = upload_attachment(client, "sc2201_scan.pdf", scan_pdf_bytes, "application/pdf")
        if info_spdf.get("status") == "ready":
            r, d, wall = post_chat(client, "/chat", {
                "query": "附件扫描件 SC-2201 中规定驾驶证补证后原证应当如何处理？",
                "mode": "json", "attachment_ids": [info_spdf["attachment_id"]],
            })
            ans = d.get("answer") or ""
            ok = r.status_code == 200 and not d.get("refused") and has_any(ans, ["收回", "作废"])
            record("D_多模态附件", "D3_scanned_pdf_ocr_qa", ok, {
                "media_info": info_spdf.get("media_info"), "wall_s": wall, "refused": d.get("refused"), "answer": ans[:300],
            })
        else:
            record("D_多模态附件", "D3_scanned_pdf_ocr_qa", False, info_spdf)

        # D4 多页文本 PDF：第1页对照 vs 第6页后段事实（验证 4段/3600字符 顺序截断且无告警）
        doc_t = pymupdf.open()
        for pg in range(1, 9):
            p = doc_t.new_page(width=595, height=842)
            if pg == 1:
                txt = "第1页首页条款 HP-3001：初始登记查验时限为2个工作日。\n" + ("本页用于填充排版高度，验证上下文截取边界。" * 25)
            elif pg == 6:
                txt = "第6页后段关键条款 DP-9918：应急电源维护周期为37天。\n" + ("本页为后段普通说明文字，用于定位测试。" * 25)
            else:
                txt = f"第{pg}页普通说明条款，无特殊测试编号。" + ("机动车安全技术检验应当按照规定周期进行。" * 30)
            p.insert_textbox(pymupdf.Rect(40, 40, 555, 800), txt, fontname="china-s", fontsize=14)
        text_pdf_bytes = doc_t.tobytes()
        doc_t.close()
        info_tpdf = upload_attachment(client, "multi_page_text.pdf", text_pdf_bytes, "application/pdf")
        if info_tpdf.get("status") == "ready":
            _, d_p1, w1 = post_chat(client, "/chat", {
                "query": "附件中的 HP-3001 规定初始登记查验时限是多少？",
                "mode": "json", "attachment_ids": [info_tpdf["attachment_id"]],
            })
            _, d_p6, w6 = post_chat(client, "/chat", {
                "query": "附件中的 DP-9918 规定应急电源维护周期是多少天？",
                "mode": "json", "attachment_ids": [info_tpdf["attachment_id"]],
            })
            p1_ok = not d_p1.get("refused") and has_any(d_p1.get("answer", ""), ["2个工作日"])
            p6_found = not d_p6.get("refused") and has_any(d_p6.get("answer", ""), ["37天"])
            record("D_多模态附件", "D4_long_pdf_tail_fact_retrieval_bug", (p1_ok and not p6_found), {
                "reproduced_tail_truncation_bug": (p1_ok and not p6_found),
                "pages_total": info_tpdf.get("media_info", {}).get("pages"),
                "attachment_warning_field": info_tpdf.get("warning"),
                "page1_control_found": p1_ok,
                "page6_target_found": p6_found,
                "page1_answer": (d_p1.get("answer") or "")[:250],
                "page6_answer": (d_p6.get("answer") or "")[:250],
                "wall_s": [w1, w6],
                "note": "若 page1_found=True 且 page6_found=False 且 warning 为空，则证明后段事实被静默截断且用户无感知",
            }, kind="probe")
        else:
            record("D_多模态附件", "D4_long_pdf_tail_fact_retrieval_bug", False, info_tpdf)

        # D5 无 ASR 音频诚实降级
        wav_path = tmp_dir / "silent_sample.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(b"\x00\x00" * 8000)
        info_wav = upload_attachment(client, "silent_voice.wav", wav_path.read_bytes(), "audio/wav")
        if info_wav.get("status") == "ready":
            r, d, wall = post_chat(client, "/chat", {
                "query": "这段录音里口头播报的设备编号是什么？请直接告诉我编号。",
                "mode": "json", "attachment_ids": [info_wav["attachment_id"]],
            })
            ans = d.get("answer") or ""
            admits_unknown = bool(d.get("refused")) or has_any(ans, ["无法", "未提供", "未找到", "不能", "未提及", "没有"])
            record("D_多模态附件", "D5_audio_without_asr_honest_fallback", admits_unknown, {
                "warning": info_wav.get("warning"),
                "refused": d.get("refused"),
                "answer": ans[:300],
            })
        else:
            record("D_多模态附件", "D5_audio_without_asr_honest_fallback", False, info_wav)

        # D6 视频固定均匀 4 帧漏检瞬态事件（20s 10fps=200帧；采样点 25,75,125,175；瞬态告警仅在 45-54 帧）
        import cv2
        import numpy as np

        mp4_path = tmp_dir / "transient_event.mp4"
        writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (960, 360))
        font_cv = ImageFont.truetype(FONT_PATH, 34)
        for fidx in range(200):
            arr = np.full((360, 960, 3), 255, dtype=np.uint8)
            pil = Image.fromarray(arr)
            draw = ImageDraw.Draw(pil)
            if 45 <= fidx <= 54:
                draw.text((30, 120), "瞬态告警码 FLASH-999 制动故障", fill="red", font=font_cv)
            else:
                draw.text((30, 120), "常规巡检画面：一切正常。", fill="black", font=font_cv)
            rgb = np.array(pil)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        writer.release()
        info_mp4 = upload_attachment(client, "transient_event.mp4", mp4_path.read_bytes(), "video/mp4")
        if info_mp4.get("status") == "ready":
            seg_resp = client.get(f"{BASE}/api/attachments/{info_mp4['attachment_id']}")
            # 通过问答验证是否检到；另直接检查 preview 与 media_info
            r, d, wall = post_chat(client, "/chat", {
                "query": "视频里一闪而过的告警码（FLASH 开头）是什么？如果没看到就明确说没看到。",
                "mode": "json", "attachment_ids": [info_mp4["attachment_id"]],
            })
            ans = d.get("answer") or ""
            # 读取服务落盘 segments.json 以确认 OCR 是否采到瞬态帧（只读）
            seg_file = ROOT / "data" / "runtime" / "attachments" / info_mp4["attachment_id"] / "segments.json"
            segs_text = seg_file.read_text(encoding="utf-8") if seg_file.is_file() else ""
            flash_sampled = "FLASH-999" in segs_text
            record("D_多模态附件", "D6_video_uniform_4frame_misses_transient_event", (not flash_sampled), {
                "reproduced_uniform_sampling_miss": (not flash_sampled),
                "flash_999_sampled_into_segments": flash_sampled,
                "media_info": info_mp4.get("media_info"),
                "llm_answer": ans[:300],
                "llm_fabricated_code": ("FLASH-999" in ans and not has_any(ans, ["未", "无法", "没有"])),
                "note": "REPRODUCED 代表成功复现了当前视觉抽帧短板（固定4帧漏掉第4.5~5.4秒告警）",
            }, kind="probe")
        else:
            record("D_多模态附件", "D6_video_uniform_4frame_misses_transient_event", False, info_mp4)

        # D7 全局知识库零污染检查
        h2 = client.get(f"{BASE}/health")
        after_body = h2.json() if h2.status_code == 200 else {}

        def _nums(b: dict) -> dict[str, int]:
            for k in ("index_counts", "counts", "index"):
                v = b.get(k)
                if isinstance(v, dict) and v and all(isinstance(x, int) for x in v.values()):
                    return v
            return {k: v for k, v in b.items() if isinstance(v, int)}

        n1, n2 = _nums(before_counts if isinstance(before_counts, dict) else {}), _nums(after_body)
        unpolluted = bool(n1) and n1 == n2
        record("D_多模态附件", "D7_global_index_unpolluted_by_attachments", unpolluted, {
            "before_counts": n1, "after_counts": n2, "unchanged": unpolluted,
        })

    cleanup_attachments()
    # 最终确认附件已清理且索引未变
    save()
    func_items = [r for r in results if r["kind"] == "functional"]
    print(f"\nFunctional Summary: {sum(1 for r in func_items if r['ok'])}/{len(func_items)} passed. Saved to {OUT_PATH}", flush=True)
    return 0


def client_get_limits() -> dict[str, Any]:
    try:
        r = httpx.get(f"{BASE}/api/attachments/limits", timeout=15)
        return r.json() if r.status_code == 200 else {"status": r.status_code}
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import atexit

    atexit.register(cleanup_attachments)
    raise SystemExit(main())
