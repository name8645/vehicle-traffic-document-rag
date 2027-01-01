# -*- coding: utf-8 -*-
"""Docker 端到端验收脚本：健康、模型连通、检索/生成/拒答、JSON/SSE、前端、上传、代码版本。

验收会上传一张测试图并写入容器索引；如需恢复 1396 块干净交付状态，执行时加 --cleanup。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8001"
ROOT = Path(__file__).resolve().parents[1]
RESULT: dict = {"base": BASE, "checks": []}


def env_llm() -> dict:
    """从本地 .env 读取云端 profile（仅用于验收请求，不打印明文密钥）。"""
    from dotenv import dotenv_values

    d = dotenv_values(ROOT / ".env")
    return {
        "provider": "api",
        "base_url": d.get("API_LLM_BASE_URL") or "",
        "model": d.get("API_LLM_MODEL") or "",
        "api_key": d.get("API_LLM_API_KEY") or "",
    }


def http(method: str, path: str, payload=None, timeout: int = 120):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return r.status, raw


def check(name: str, ok: bool, detail):
    RESULT["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ": " + str(detail)[:300], flush=True)
    return ok


def cleanup_container() -> dict:
    """重建容器恢复 1396 块干净交付状态（剔除验收上传的测试文档）。"""
    script = ROOT / "scripts" / "docker_run_nobind.py"
    r = subprocess.run([sys.executable, "-u", str(script), "--recreate"],
                       cwd=ROOT, capture_output=True, text=True)
    info: dict = {"ok": r.returncode == 0, "tail": (r.stdout + r.stderr).strip()[-400:]}
    if info["ok"]:
        for _ in range(60):
            try:
                st, raw = http("GET", "/health", timeout=6)
                h = json.loads(raw)
                idx = h.get("index_counts") or {}
                if st == 200 and idx.get("vector") == 1396 and idx.get("bm25") == 1396:
                    info["index_counts"] = idx
                    break
            except Exception:
                pass
            time.sleep(2)
        else:
            info["ok"] = False
            info["detail"] = "重建后 120s 内 /health 未恢复到 1396/1396"
    print("CLEANUP ", "PASS" if info["ok"] else "FAIL", ": ",
          {k: v for k, v in info.items() if k != "tail"}, flush=True)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Docker 端到端验收")
    ap.add_argument("--cleanup", action="store_true", help="验收后重建容器恢复 1396 块干净交付状态")
    args = ap.parse_args()

    # 等待容器冷启动就绪（加载 embedding / reranker 模型）
    for i in range(60):
        try:
            st, raw = http("GET", "/health", timeout=6)
            if st == 200:
                break
        except Exception:
            time.sleep(2)
    else:
        check("service_ready", False, "120s 内 /health 未就绪")
        return 1

    # 0. 宿主模型服务在线
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/health", timeout=5) as r:
            check("host_llama_online", r.status == 200, r.read().decode())
    except Exception as e:
        check("host_llama_online", False, str(e))

    # 1. 容器代码版本与镜像
    v = subprocess.run(
        ["docker", "exec", "vehicle-rag-app", "/opt/venv/bin/python", "-c",
         "from app.retrieval.query_rewrite import COLLOQUIAL_SYNONYMS; from app.generation.prompts import PROMPT_VERSION; from app.generation.llm import sanitize_error; print(len(COLLOQUIAL_SYNONYMS), PROMPT_VERSION, callable(sanitize_error))"],
        capture_output=True, text=True,
    )
    check("container_code_version", v.returncode == 0 and "11 v1.1 True" in v.stdout, (v.stdout or v.stderr).strip())

    # 2. /health
    st, raw = http("GET", "/health")
    health = json.loads(raw)
    idx = health.get("index_counts") or {}
    check("health", st == 200 and health.get("status") == "ok" and idx.get("vector") == 1396 and idx.get("bm25") == 1396 and not health.get("warnings"), health)

    # 3. /api/overview（字段名与 app/api/ui.py 响应保持一致）
    st, raw = http("GET", "/api/overview")
    ov = json.loads(raw)
    ov_idx = ov.get("index_counts") or {}
    check("overview_llm",
          st == 200 and ov.get("llm_reachable") is True
          and ov.get("llm_provider") == "api"
          and bool(ov.get("llm_model"))
          and ov_idx.get("vector") == 1396 and ov_idx.get("bm25") == 1396,
          {"llm_reachable": ov.get("llm_reachable"), "llm_provider": ov.get("llm_provider"),
           "llm_model": ov.get("llm_model"), "index_counts": ov_idx})

    # 4. /api/llm/config 掩码与容器双档配置
    st, raw = http("GET", "/api/llm/config")
    cfg = json.loads(raw)
    profiles = cfg.get("profiles") or {}
    has_mask = "****" in (cfg.get("active", {}).get("key_masked") or "")
    check("llm_config_masked", st == 200 and has_mask and cfg.get("provider") == "api"
          and "host.docker.internal" in (profiles.get("local", {}).get("base_url") or ""),
          {"provider": cfg.get("provider"), "model": cfg.get("active", {}).get("model"),
           "key_masked": cfg.get("active", {}).get("key_masked"),
           "local_base_url": profiles.get("local", {}).get("base_url")})

    # 4b. 真实云端 API 连通性（/api/llm/test，不落盘、不切换）
    cloud = env_llm()
    if cloud["api_key"]:
        try:
            st, raw = http("POST", "/api/llm/test", cloud, timeout=90)
            t = json.loads(raw)
            check("cloud_api_test", st == 200 and t.get("ok") is True and t.get("provider") == "api",
                  {"ok": t.get("ok"), "model": t.get("model"), "latency_ms": t.get("latency_ms"), "detail": t.get("detail")})
        except Exception as e:
            check("cloud_api_test", False, str(e))

    # 5. /chat JSON：核心 + 新口语扩词 + 库外拒答
    cases = [
        ("core", "机动车驾驶证记分周期是多长时间？", False, ("12", "个月")),
        ("colloquial_helmet", "不戴头盔罚多少钱", False, None),
        ("colloquial_renew", "换驾驶证要啥材料", False, None),
        ("colloquial_transfer", "车卖掉过户要什么材料", False, None),
        ("refuse_outside", "深圳市电动自行车上牌需要哪些材料？", True, None),
    ]
    answers = {}
    for name, q, expect_refuse, keywords in cases:
        st, raw = http("POST", "/chat", {"query": q, "mode": "json"})
        b = json.loads(raw)
        answers[name] = b
        # 与 MS0 拒答口径一致：拒答时 citations=[]；正常回答才要求带引用
        cites = b.get("citations") or []
        ok = (
            st == 200
            and b.get("refused") is expect_refuse
            and b.get("generation_source") == ("refused" if expect_refuse else "llm")
            and b.get("llm_provider") == "api"
            and (len(cites) == 0 if expect_refuse else len(cites) > 0)
            and (keywords is None or all(k in b.get("answer", "") for k in keywords))
        )
        check("chat_json_" + name, ok, {
            "refused": b.get("refused"), "source": b.get("generation_source"),
            "provider": b.get("llm_provider"), "latency_ms": b.get("latency_ms"),
            "citations": len(b.get("citations") or []), "answer_head": b.get("answer", "")[:120],
        })

    # 6. /chat SSE 事件顺序与内容一致性
    st, raw = http("POST", "/chat", {"query": "闯红灯扣几分", "mode": "stream"})
    events = []
    for line in raw.splitlines():
        if line.startswith("event: "):
            events.append(line[7:].strip())
    datas = [json.loads(ln[6:]) for ln in raw.splitlines() if ln.startswith("data: ")]
    sse_text = "".join(d.get("text", "") for d in datas if "text" in d)
    done = datas[-1] if datas else {}
    check("chat_sse", st == 200 and events[0] == "references" and events[-1] == "done" and "event: error" not in raw and "6" in sse_text and "分" in sse_text and done.get("generation_source") == "llm" and done.get("llm_provider") == "api", {
        "events_head": events[:3], "events_tail": events[-2:], "source": done.get("generation_source"), "answer_head": sse_text[:100],
    })

    # 7. 前端静态资源
    st, raw = http("GET", "/")
    import re
    assets = re.findall(r'src="(/assets/[^"]+)"', raw)
    check("frontend_index", st == 200 and "<div id=\"app\"" in raw and bool(assets), {"assets": assets})
    if assets:
        st2, raw2 = http("GET", assets[0])
        check("frontend_asset", st2 == 200 and len(raw2) > 10000, {"bytes": len(raw2)})

    # 8. 图片上传（容器内 OCR + 入库）：带中文文字样张，验证真实 OCR 产出新块
    from PIL import Image, ImageDraw, ImageFont
    import io
    img = Image.new("RGB", (900, 160), "white")
    draw = ImageDraw.Draw(img)
    font_path = "C:/Windows/Fonts/msyh.ttc"
    font = ImageFont.truetype(font_path, 34) if Path(font_path).exists() else ImageFont.load_default()
    draw.text((20, 25), "机动车驾驶证记分周期为十二个月", fill="black", font=font)
    draw.text((20, 85), "驾驶机动车闯红灯一次记6分", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    boundary = "----wbAcceptanceBoundary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"acceptance.png\"\r\nContent-Type: image/png\r\n\r\n".encode()
        + buf.getvalue()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        BASE + "/ingest/upload", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            up = json.loads(r.read().decode("utf-8"))
        job_id = up.get("job_id") or (up.get("job") or {}).get("job_id")
        for _ in range(40):
            _, jraw = http("GET", f"/ingest/{job_id}")
            jb = json.loads(jraw)
            state = jb.get("status") or (jb.get("job") or {}).get("status")
            if state in ("done", "failed"):
                break
            time.sleep(2)
        ok_upload = state == "done" and not (jb.get("errors") or []) and (jb.get("chunk_count") or 0) > 1396
        check("ingest_upload_image", ok_upload, {"job_id": job_id, "status": state, "chunk_count": jb.get("chunk_count"), "errors": jb.get("errors"), "detail": jb.get("message")})
        _, hraw = http("GET", "/health")
        h2 = json.loads(hraw)
        check("health_after_upload", h2.get("index_counts", {}).get("vector") == h2.get("index_counts", {}).get("bm25") > 1396, h2.get("index_counts"))
    except Exception as e:
        check("ingest_upload_image", False, str(e))

    # 8b. 真实 API 失败（错误 key → 401）自动回退本地模型，测完恢复真实配置
    if cloud["api_key"]:
        bad = dict(cloud, api_key="sk-" + "0" * 32)
        try:
            http("PUT", "/api/llm/config", bad, timeout=90)
            _, raw = http("POST", "/chat", {"query": "闯红灯扣几分", "mode": "json"}, timeout=180)
            fb = json.loads(raw)
            reason = fb.get("degraded_reason") or ""
            check("cloud_failure_fallback_local", fb.get("generation_source") == "llm_local_fallback"
                  and fb.get("llm_provider") == "local" and fb.get("degraded") is True
                  and "6" in fb.get("answer", "") and cloud["api_key"] not in reason,
                  {"source": fb.get("generation_source"), "provider": fb.get("llm_provider"),
                   "key_leaked": cloud["api_key"] in reason, "answer_head": fb.get("answer", "")[:100]})
        except Exception as e:
            check("cloud_failure_fallback_local", False, str(e))
        finally:
            http("PUT", "/api/llm/config", cloud, timeout=90)

    # 9. 容器日志
    lg = subprocess.run(["docker", "logs", "--tail", "60", "vehicle-rag-app"], capture_output=True, text=True)
    bad = [ln for ln in (lg.stdout + "\n" + lg.stderr).splitlines() if "ERROR" in ln or "Traceback" in ln]
    check("container_no_errors", not bad, bad[:5])

    RESULT["all_passed"] = all(c["ok"] for c in RESULT["checks"])
    if args.cleanup:
        RESULT["cleanup"] = cleanup_container()
    (ROOT / "logs" / "docker_acceptance.json").write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL_PASSED=", RESULT["all_passed"], flush=True)
    ok = RESULT["all_passed"] and (not args.cleanup or RESULT["cleanup"]["ok"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
