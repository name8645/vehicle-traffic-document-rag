"""MS1 回归：证据坐标契约、显存互斥调度、VLM 网关、OCR bbox、会话记忆与指代消解。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app.api import chat as chat_api
from app.agent.memory import SessionStore, extract_topic, get_session_store, resolve_standalone_query
from app.evidence.models import BoundingBox, EvidenceItem, EvidenceRef, ImageQualityReport, TimeSpan
from app.evidence.store import get_evidence, list_evidence, put_evidence, verify_refs
from app.main import app
from app.vision import model_manager
from app.vision.image_quality import check_image_quality
from app.vision.ocr_layout import extract_ocr_layout, to_plain_text
from app.vision.vlm_client import ImageInput, VisionLLMClient, VisionUnavailable


@pytest.fixture(autouse=True)
def _isolate_runtime(tmp_path: Path, monkeypatch):
    settings_stub = type("S", (), {"runtime_dir": tmp_path})()
    monkeypatch.setattr("app.agent.memory.get_settings", lambda: settings_stub)
    monkeypatch.setattr("app.evidence.store.get_settings", lambda: settings_stub)


def test_bounding_box_normalization_and_iou():
    box = BoundingBox.from_pixels(10, 20, 110, 120, 200, 400, label="sign", confidence=0.9)
    assert [round(v, 3) for v in box.as_list()] == [0.05, 0.05, 0.55, 0.3]
    assert box.to_pixels(200, 400) == (10, 20, 110, 120)
    assert box.iou(box) == pytest.approx(1.0)
    assert box.iou(BoundingBox(x0=0.6, y0=0.6, x1=0.9, y1=0.9)) == 0.0
    with pytest.raises(ValueError):
        BoundingBox(x0=0.7, y0=0.1, x1=0.3, y1=0.9)
    assert TimeSpan(start_s=4.2, end_s=5.8).label == "[00:04 - 00:06]"


def test_evidence_store_and_ref_verification():
    a = put_evidence(EvidenceItem(evidence_id="ev_ms1_a", source_type="kb_pdf", trace_id="tr1", page=3, text="条文"))
    b = put_evidence(EvidenceItem(evidence_id="ev_ms1_b", source_type="attachment_img", trace_id="tr2",
                                  bbox=BoundingBox(x0=0.1, y0=0.2, x1=0.5, y1=0.6), text="红底横幅"))
    assert get_evidence("ev_ms1_a").page == 3
    assert len(list_evidence("tr1")) >= 1
    assert verify_refs([EvidenceRef(citation_index=1, evidence_id="ev_ms1_a")], "tr1")["ok"] is True
    bad = verify_refs([EvidenceRef(citation_index=1, evidence_id="ev_not_exist")], "tr1")
    assert bad["ok"] is False and "ev_not_exist" in bad["missing"]
    cross = verify_refs([EvidenceRef(citation_index=1, evidence_id="ev_ms1_b")], "tr1")
    assert cross["ok"] is False and "ev_ms1_b" in cross["cross_trace"]
    assert a.evidence_id and b.bbox.x1 == 0.5


def test_model_manager_rejects_insufficient_vram(monkeypatch):
    mgr = model_manager.ModelManager()
    monkeypatch.setattr(model_manager, "gpu_memory_mb", lambda: {"total": 8188, "used": 7400, "free": 788})
    with pytest.raises(model_manager.ModelInsufficientVRAM) as exc:
        mgr.acquire("V", model_key="vlm:local")
    assert "显存不足" in str(exc.value) and "788" in str(exc.value)
    monkeypatch.setattr(model_manager, "gpu_memory_mb", lambda: {"total": 8188, "used": 1000, "free": 7188})
    with mgr.exclusive("V", model_key="vlm:local") as rec:
        assert rec["to"] == "V" and mgr.active_mode == "V"
        assert "vlm:local" in mgr.status()["loaded"]
    assert "vlm:local" not in mgr.status()["loaded"]


def test_vlm_client_local_and_api(monkeypatch):
    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "红色横幅，禁止通行"}}], "usage": {"total_tokens": 42}}

    class _Client:
        def __init__(self, **kwargs):
            captured["timeout"] = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json, headers):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return _Resp()

    monkeypatch.setattr("app.vision.vlm_client.httpx.Client", _Client)
    mgr = model_manager.ModelManager()
    monkeypatch.setattr("app.vision.vlm_client.get_model_manager", lambda: mgr)
    monkeypatch.setattr(model_manager, "gpu_memory_mb", lambda: {"total": 8188, "used": 500, "free": 7688})
    img = Image.new("RGB", (2000, 1200), (220, 30, 30))
    res = VisionLLMClient(backend="local", base_url="http://127.0.0.1:11435", model="qwen2.5-vl-3b").inspect_images(
        [ImageInput.from_pil(img, max_side=512, roi=[0.0, 0.0, 0.5, 0.5])], "描述画面颜色"
    )
    assert res.text == "红色横幅，禁止通行" and res.provider == "local" and res.image_tokens_est > 0
    content = captured["json"]["messages"][0]["content"]
    assert content[0]["type"] == "text" and content[1]["type"] == "image_url"
    assert captured["json"]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    res2 = VisionLLMClient(backend="api", base_url="https://vlm.example.com", model="v", api_key="sk-secret").inspect_images(
        [ImageInput(base64_data="AAAA", detail="low")], "看图"
    )
    assert res2.provider == "api" and captured["headers"]["Authorization"] == "Bearer sk-secret"

    class _FailClient(_Client):
        def post(self, *args, **kwargs):
            raise RuntimeError("connection refused")

    monkeypatch.setattr("app.vision.vlm_client.httpx.Client", _FailClient)
    with pytest.raises(VisionUnavailable):
        VisionLLMClient(backend="local", base_url="http://127.0.0.1:11435").inspect_images(
            [ImageInput(base64_data="AAAA", detail="low")], "看图"
        )


def test_ocr_layout_keeps_bbox_and_image_quality(tmp_path: Path, monkeypatch):
    font_path = "C:/Windows/Fonts/msyh.ttc"
    img = Image.new("RGB", (800, 400), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, 26) if Path(font_path).exists() else ImageFont.load_default()
    draw.text((60, 30), "机动车驾驶证有效期审查", fill="black", font=font)
    draw.text((60, 140), "记分周期十二个月", fill="black", font=font)
    p = tmp_path / "doc.png"
    img.save(p)
    lines = extract_ocr_layout(p)
    assert len(lines) >= 2
    assert all(0 <= l.bbox.x0 <= l.bbox.x1 <= 1.0 and 0 <= l.bbox.y0 <= l.bbox.y1 <= 1.0 for l in lines)
    assert "记分周期十二个月" in to_plain_text(lines)
    report = check_image_quality(p)
    assert report.quality_gate in ("pass", "warn") and report.width == 800
    class _HugeImage:
        size = (50000, 50000)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(Image, "open", lambda _p: _HugeImage())
    bomb = check_image_quality(tmp_path / "bomb.png")
    assert bomb.quality_gate == "fail" and "像素炸弹" in "".join(bomb.reasons)


def test_session_store_owner_isolation_and_anaphora(tmp_path, monkeypatch):
    monkeypatch.setattr("app.agent.memory.get_settings", lambda: type("S", (), {"runtime_dir": tmp_path})())
    store = SessionStore()
    s1 = store.create_session("alice", "交管咨询")
    s2 = store.create_session("bob", "别的会话")
    assert store.get_session(s1["id"], "alice") is not None
    assert store.get_session(s1["id"], "bob") is None
    assert len(store.list_sessions("alice")) == 1
    store.append_message(s1["id"], "user", "机动车驾驶证有效期分为哪几种？", owner_id="alice")
    store.append_message(s1["id"], "assistant", "六年、十年、长期", owner_id="alice")
    msgs = store.get_messages(s1["id"], "alice")
    assert len(msgs) == 2
    assert extract_topic("机动车驾驶证有效期分为哪几种？")
    standalone, used, reason = resolve_standalone_query("那它呢？再具体说说。", msgs)
    assert used is True and reason == "anaphora_topic_anchor"
    assert "机动车驾驶证" in standalone
    standalone2, used2, _ = resolve_standalone_query("饮酒后驾驶怎么罚？", msgs)
    assert used2 is False and standalone2 == "饮酒后驾驶怎么罚？"
    assert store.delete_session(s1["id"], "bob") is False
    assert store.delete_session(s1["id"], "alice") is True
    assert s2["id"]


class _FakeLLM:
    provider = "local"
    model = "qwen3.5-9b"
    available = True

    def generate(self, query, context):
        return "六年、十年、长期"

    def stream(self, query, context):
        yield "六年、十年、长期"


def test_chat_session_persists_and_resolves_anaphora(monkeypatch):
    seen = []

    def _prepare(req, owner_id=None):
        seen.append(req.query)
        from app.schemas import Citation, RetrievedHit, Chunk
        from app.generation.refusal import RefusalDecision

        chunk = Chunk(chunk_id="c1", doc_id="d1", title="机动车驾驶证申领和使用规定",
                      title_path=[], page=1, type="text", content="机动车驾驶证有效期分为六年、十年和长期。")
        hit = RetrievedHit(chunk=chunk, score=0.9, rank=1)
        cit = Citation(index=1, chunk_id="c1", doc_id="d1", title=chunk.title, page=1,
                       source_url="", excerpt=chunk.content[:240], matched_quote=chunk.content)
        return None, [hit], [cit], "ctx", RefusalDecision(False, False, "", 0.9, "", "")

    monkeypatch.setattr(chat_api, "_prepare", _prepare)
    monkeypatch.setattr(chat_api, "LLMClient", lambda: _FakeLLM())
    client = TestClient(app)
    created = client.post("/api/v1/sessions", headers={"X-Owner-Id": "u1"}).json()
    sid = created["id"]
    r1 = client.post("/api/v1/chat", json={"query": "机动车驾驶证有效期分为哪几种？", "mode": "json", "session_id": sid},
                     headers={"X-Owner-Id": "u1"})
    assert r1.status_code == 200 and r1.json()["rewrite_used"] is False
    r2 = client.post("/api/v1/chat", json={"query": "那它呢？再具体说说。", "mode": "json", "session_id": sid},
                     headers={"X-Owner-Id": "u1"})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["rewrite_used"] is True and "机动车驾驶证" in d2["standalone_query"]
    assert "机动车驾驶证" in seen[-1]
    history = client.get(f"/api/v1/sessions/{sid}", headers={"X-Owner-Id": "u1"}).json()["messages"]
    assert len(history) == 4
    assert client.get(f"/api/v1/sessions/{sid}", headers={"X-Owner-Id": "u2"}).status_code == 404
