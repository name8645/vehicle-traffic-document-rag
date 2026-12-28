"""API 失败自动回退本地模型、多页图片 OCR 与口语规范化扩展测试。"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient
from PIL import Image

from app.api import chat as chat_api
from app.config import get_settings
from app.generation.judge import JudgeVerdict
from app.generation.prompts import REFUSAL_MESSAGE
from app.ingest.ocr import ImageOcrParser, ScanPdfOcr
from app.main import app
from app.schemas import Chunk, DocumentMeta, RetrievalTrace, RetrievedHit


class _Retr:
    def counts(self):
        return {"vector": 1, "bm25": 1}

    def retrieve(self, query, config="C", top_k=None, city=None, use_rewrite=False):
        chunk = Chunk(
            chunk_id="c1", doc_id="text__163_jifen", title="记分管理办法",
            title_path=["第二章"], page=3, type="text", content="一次记6分。",
        )
        hits = [RetrievedHit(chunk=chunk, score=0.9, rerank_score=0.99, rank=1)]
        return RetrievalTrace(config=config, query=query, vector_hits=[], final_hits=hits, fused_hits=hits)


class _NoJudge:
    available = False


class _FailingApiLLM:
    available = True
    provider = "api"
    model = "gpt-x"

    def generate(self, query, context):
        raise RuntimeError("HTTP 503: upstream unavailable")

    def stream(self, query, context):
        raise RuntimeError("HTTP 503: upstream unavailable")


class _LocalLLM:
    available = True
    provider = "local"
    model = "qwen3.5-9b"

    def generate(self, query, context):
        return "本地模型回答：一次记6分[1]"

    def stream(self, query, context):
        yield "本地模型回答："
        yield "一次记6分[1]"


class _FailingLocalLLM(_LocalLLM):
    def generate(self, query, context):
        raise RuntimeError("local connection refused")

    def stream(self, query, context):
        raise RuntimeError("local connection refused")


def _setup(monkeypatch, local_llm=None, fallback_enabled=True):
    monkeypatch.setattr(chat_api, "HybridRetriever", _Retr)
    monkeypatch.setattr(chat_api, "_get_judges", lambda: _NoJudge())
    monkeypatch.setattr(chat_api, "log_request", lambda payload: None)
    monkeypatch.setattr(chat_api, "LLMClient", lambda: _FailingApiLLM())
    monkeypatch.setattr(chat_api, "local_fallback_client", lambda settings=None, active=None: local_llm)
    monkeypatch.setattr(get_settings(), "llm_api_fallback_to_local", fallback_enabled)
    return TestClient(app)


def test_api_failure_falls_back_to_local_json(monkeypatch):
    client = _setup(monkeypatch, local_llm=_LocalLLM())
    res = client.post("/chat", json={"query": "闯红灯扣几分", "mode": "json"})
    assert res.status_code == 200
    b = res.json()
    assert b["generation_source"] == "llm_local_fallback"
    assert b["degraded"] is True and "已自动切换本地模型" in b["degraded_reason"]
    assert b["llm_provider"] == "local" and b["llm_model"] == "qwen3.5-9b"
    assert "一次记6分" in b["answer"] and b["citations"]


def test_api_failure_falls_back_to_local_sse(monkeypatch):
    client = _setup(monkeypatch, local_llm=_LocalLLM())
    with client.stream("POST", "/chat", json={"query": "闯红灯扣几分", "mode": "stream"}) as r:
        text = "".join(r.iter_text())
    events = [json.loads(ln[6:]) for ln in text.splitlines() if ln.startswith("data: ")]
    assert events[-1]["generation_source"] == "llm_local_fallback"
    assert events[-1]["llm_provider"] == "local" and events[-1]["degraded"] is True
    assert "本地模型回答" in text and "event: error" not in text


def test_api_fallback_disabled_or_local_unavailable_degrades_to_excerpt(monkeypatch):
    client = _setup(monkeypatch, local_llm=None, fallback_enabled=False)
    b = client.post("/chat", json={"query": "闯红灯扣几分", "mode": "json"}).json()
    assert b["generation_source"] == "fallback" and b["degraded"] is True
    assert "降级模式" in b["answer"]

    client2 = _setup(monkeypatch, local_llm=_FailingLocalLLM(), fallback_enabled=True)
    b2 = client2.post("/chat", json={"query": "闯红灯扣几分", "mode": "json"}).json()
    assert b2["generation_source"] == "fallback" and "API 与本地模型均失败" in b2["degraded_reason"]


def test_multipage_tiff_ocr_emits_pages(tmp_path, monkeypatch):
    settings = get_settings()
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    img_path = raw / "images" / "two_pages.tiff"
    Image.new("RGB", (80, 30), "white").save(img_path, save_all=True, append_images=[Image.new("RGB", (80, 30), "white")])
    monkeypatch.setattr(settings, "raw_dir", raw)

    pages = {
        0: "第一条 机动车驾驶证记分周期为十二个月。",
        1: "第十条 一次记6分。",
    }
    seen = []

    def fake_ocr(self, img):
        # 用像素值区分两帧（第一帧全白，第二帧右上角置黑）
        idx = 1 if img[0, -1, 0] == 0 else 0
        seen.append(idx)
        return [([0, 0, 200, 30], pages[idx], 0.95)]

    frame2 = Image.new("RGB", (80, 30), "white")
    frame2.putpixel((79, 0), (0, 0, 0))
    Image.new("RGB", (80, 30), "white").save(img_path, save_all=True, append_images=[frame2])
    monkeypatch.setattr(ScanPdfOcr, "_ocr_ndarray", fake_ocr)

    doc = DocumentMeta(doc_id="uploads__two_pages", title="双页图片", type="scan", file="images/two_pages.tiff")
    parser = ImageOcrParser()
    blocks = parser.parse(doc)
    assert sorted(seen) == [0, 1]
    assert {b.page for b in blocks} == {1, 2}
    assert any("记分周期" in b.content for b in blocks)
    assert any("一次记6分" in b.content for b in blocks)
    assert set(parser.page_confidence.keys()) == {1, 2}
