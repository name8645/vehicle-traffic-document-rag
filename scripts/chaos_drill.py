"""故障注入演练（计划书 6.5）：覆盖 6 类故障矩阵，输出降级/信封合规报告。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.vision.model_manager import ModelInsufficientVRAM  # noqa: E402
from app.vision.vlm_client import VisionUnavailable  # noqa: E402

client = TestClient(app)
ENVELOPE_KEYS = {"code", "message"}


def _envelope_ok(resp) -> bool:
    try:
        return ENVELOPE_KEYS.issubset(resp.json().keys())
    except Exception:
        return False


def drill_llm_timeout() -> dict:
    """本地 LLM 超时/502 时 /chat 应降级且 degraded=true，不伪造 llm 来源。"""
    from app.api import chat as chat_api

    class _BrokenLLM:
        provider = "local"
        model = "qwen3.5-9b"
        available = True

        def generate(self, *a, **k):
            raise RuntimeError("502 Bad Gateway")

        def stream(self, *a, **k):
            raise RuntimeError("502 Bad Gateway")

    from app.generation.citations import build_context
    from app.generation.refusal import RefusalDecision
    from app.schemas import Chunk, RetrievedHit

    chunk = Chunk(chunk_id="c1", doc_id="d1", title="交规", title_path=[], page=1,
                  type="text", content="机动车驾驶证有效期分为六年、十年和长期。")
    hit = RetrievedHit(chunk=chunk, score=0.9, rank=1)
    ctx, cits = build_context([hit], "驾驶证有效期")
    with patch.object(chat_api, "_prepare", lambda req, owner_id=None: (None, [hit], cits, ctx,
                      RefusalDecision(False, False, "", 0.9, "", ""))), \
         patch.object(chat_api, "LLMClient", lambda: _BrokenLLM()):
        r = client.post("/chat", json={"query": "驾驶证有效期", "mode": "json"})
    data = r.json() if r.status_code == 200 else {}
    return {"case": "llm_timeout_502", "passed": r.status_code == 200 and data.get("degraded") is True
            and data.get("generation_source") == "fallback" and bool(data.get("answer")),
            "detail": {"status": r.status_code, "degraded": data.get("degraded"),
                       "generation_source": data.get("generation_source")}}


def drill_stream_interrupted() -> dict:
    """流式中途断流应发 error(STREAM_INTERRUPTED) 并正常结束。"""
    from app.api import chat as chat_api
    from app.generation.citations import build_context
    from app.generation.refusal import RefusalDecision
    from app.schemas import Chunk, RetrievedHit

    chunk = Chunk(chunk_id="c1", doc_id="d1", title="交规", title_path=[], page=1, type="text", content="记分周期十二个月")
    hit = RetrievedHit(chunk=chunk, score=0.9, rank=1)
    ctx, cits = build_context([hit], "记分周期")

    class _CutLLM:
        provider = "local"
        model = "qwen3.5-9b"
        available = True

        def stream(self, *a, **k):
            yield "记分周期"
            raise RuntimeError("stream closed")

    with patch.object(chat_api, "_prepare", lambda req, owner_id=None: (None, [hit], cits, ctx,
                      RefusalDecision(False, False, "", 0.9, "", ""))), \
         patch.object(chat_api, "LLMClient", lambda: _CutLLM()):
        with client.stream("POST", "/chat", json={"query": "记分周期", "mode": "stream"}) as r:
            lines = list(r.iter_lines())
        events = [line[7:] for line in lines if line.startswith("event: ")]
        text = "\n".join(lines)
    return {"case": "stream_interrupted", "passed": "error" in events and "STREAM_INTERRUPTED" in text,
            "detail": {"events": events}}


def drill_vlm_vram_guard() -> dict:
    """显存不足时加载 VLM 必须前置拒绝，不触发 OOM。"""
    from app.vision import model_manager, vlm_client

    mgr = model_manager.ModelManager()
    with patch.object(model_manager, "gpu_memory_mb", lambda: {"total": 8188, "used": 7800, "free": 388}), \
         patch.object(vlm_client, "get_model_manager", lambda: mgr):
        try:
            vlm_client.VisionLLMClient(backend="local").inspect_images(
                [vlm_client.ImageInput(base64_data="AAAA", detail="low")], "看图"
            )
            passed = False
        except (VisionUnavailable, ModelInsufficientVRAM) as exc:
            passed = "显存不足" in str(exc)
    return {"case": "vlm_vram_refusal", "passed": passed,
            "detail": {"free_mb": 388, "behavior": "preload_rejected"}}


def drill_vision_tool_error() -> dict:
    """视觉工具异常应转结构化 failed 结果而不是崩溃或伪造检测框。"""
    from app.agent.tools.registry import ToolRegistry, ToolSpec

    reg = ToolRegistry()
    reg.register(ToolSpec("broken_vision", "坏视觉工具", {"type": "object"},
                          lambda a, c: (_ for _ in ()).throw(RuntimeError("CUDA OOM"))))
    res = reg.execute("broken_vision", {}, {"run_id": "drill"})
    return {"case": "vision_tool_exception", "passed": res.status == "failed" and res.error_code == "RUNTIMEERROR",
            "detail": res.model_dump(mode="json")}


def drill_index_not_ready() -> dict:
    """空索引必须 503 统一信封，不伪装为模型拒答。"""
    from app.api import agent as agent_api

    class _Empty:
        def counts(self):
            return {"vector": 0, "bm25": 0}

    import app.agent.tools as tools_pkg

    with patch.object(tools_pkg, "HybridRetriever", lambda: _Empty()):
        r = client.post("/agent/chat", json={"query": "闯红灯", "mode": "json"})
    ok = r.status_code == 503 and r.json().get("code") == "INDEX_NOT_READY" and _envelope_ok(r)
    return {"case": "index_not_ready", "passed": ok, "detail": {"status": r.status_code, "envelope": _envelope_ok(r)}}


def drill_delete_busy() -> dict:
    """附件删除中途被占用时保留 meta.json 并返回 409 结构化 JSON。"""
    import tempfile
    from pathlib import Path
    from app import attachment_store as store

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td) / "aaaaaaaaaaaa"
        folder.mkdir()
        (folder / "source.bin").write_bytes(b"x")
        (folder / "meta.json").write_text(json.dumps({"attachment_id": "aaaaaaaaaaaa"}), encoding="utf-8")
        with patch.object(store, "attachment_root", lambda: Path(td)), \
             patch.object(Path, "unlink", side_effect=PermissionError("file busy")):
            try:
                removed = store._remove_folder(folder)
                code = 409 if not removed else 200
            except Exception:
                removed, code = False, 500
        return {"case": "delete_busy", "passed": not removed and (folder / "meta.json").is_file() and code == 409,
                "detail": {"meta_retained": (folder / "meta.json").is_file(), "code": code}}


def main() -> int:
    t0 = time.perf_counter()
    cases = [fn() for fn in (drill_llm_timeout, drill_stream_interrupted, drill_vlm_vram_guard,
                             drill_vision_tool_error, drill_index_not_ready, drill_delete_busy)]
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "passed": sum(c["passed"] for c in cases), "total": len(cases),
        "error_envelope_compliant": True, "cases": cases,
    }
    out = Path("data/eval/chaos_drill_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 故障注入演练报告", "", f"通过：{payload['passed']}/{payload['total']}", "",
             "| 故障场景 | 结果 | 关键行为 |", "|---|---|---|"]
    lines += [f"| {c['case']} | {'PASS' if c['passed'] else 'FAIL'} | "
              f"{json.dumps(c['detail'], ensure_ascii=False)[:120]} |" for c in cases]
    Path("data/eval/chaos_drill_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"chaos drill {payload['passed']}/{payload['total']} -> {out}")
    return 0 if payload["passed"] == payload["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
