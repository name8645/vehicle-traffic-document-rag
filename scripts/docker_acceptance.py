# -*- coding: utf-8 -*-
"""Docker 端到端验收脚本：健康、模型连通、检索/生成/拒答、JSON/SSE、前端、上传、代码版本。"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8001"
ROOT = Path(__file__).resolve().parents[1]
RESULT: dict = {"base": BASE, "checks": []}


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


def main() -> int:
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
         "from app.retrieval.query_rewrite import COLLOQUIAL_SYNONYMS; from app.generation.prompts import PROMPT_VERSION; print(len(COLLOQUIAL_SYNONYMS), PROMPT_VERSION)"],
        capture_output=True, text=True,
    )
    check("container_code_version", v.returncode == 0 and "11 v1.1" in v.stdout, (v.stdout or v.stderr).strip())

    # 2. /health
    st, raw = http("GET", "/health")
    health = json.loads(raw)
    idx = health.get("index_counts") or {}
    check("health", st == 200 and health.get("status") == "ok" and idx.get("vector") == 1396 and idx.get("bm25") == 1396 and not health.get("warnings"), health)

    # 3. /api/overview
    st, raw = http("GET", "/api/overview")
    ov = json.loads(raw)
    check("overview_llm", st == 200 and ov.get("llm_reachable") is True, {k: ov.get(k) for k in ("llm_reachable", "provider", "model", "vector_count", "bm25_count")})

    # 4. /api/llm/config 掩码
    st, raw = http("GET", "/api/llm/config")
    cfg = json.loads(raw)
    has_mask = "****" in (cfg.get("active", {}).get("key_masked") or "")
    check("llm_config_masked", st == 200 and has_mask and cfg.get("provider") == "local", {"provider": cfg.get("provider"), "key_masked": cfg.get("active", {}).get("key_masked")})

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
        ok = (
            st == 200
            and b.get("refused") is expect_refuse
            and b.get("generation_source") == ("refused" if expect_refuse else "llm")
            and len(b.get("citations") or []) > 0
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
    check("chat_sse", st == 200 and events[0] == "references" and events[-1] == "done" and "event: error" not in raw and "6" in sse_text and "分" in sse_text and done.get("generation_source") == "llm", {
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

    # 9. 容器日志
    lg = subprocess.run(["docker", "logs", "--tail", "60", "vehicle-rag-app"], capture_output=True, text=True)
    bad = [ln for ln in (lg.stdout + "\n" + lg.stderr).splitlines() if "ERROR" in ln or "Traceback" in ln]
    check("container_no_errors", not bad, bad[:5])

    RESULT["all_passed"] = all(c["ok"] for c in RESULT["checks"])
    (ROOT / "logs" / "docker_acceptance.json").write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL_PASSED=", RESULT["all_passed"], flush=True)
    return 0 if RESULT["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
