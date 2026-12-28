"""多模态链路、统一错误处理、流/JSON 一致性与模型服务切换测试（不依赖外部 LLM）。"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api import chat as chat_api
from app.api.ingest import _detect_upload_type
from app.config import get_settings
from app.generation.citations import build_context
from app.generation.judge import JudgeVerdict
from app.generation.llm import LLMClient
from app.generation.prompts import REFUSAL_MESSAGE
from app.ingest.ocr import ImageOcrParser, ScanPdfOcr
from app.ingest.parser import HtmlParser
from app.ingest.pipeline import select_parsers
from app.main import app
from app.schemas import Chunk, DocumentMeta, RetrievedHit, RetrievalTrace


def _hit(cid="c1", content="机动车驾驶证记分周期为十二个月，一次记6分。", rerank=0.99, kind="text", table_id=None):
    chunk = Chunk(
        chunk_id=cid,
        doc_id="text__163_jifen",
        title="道路交通安全违法行为记分管理办法",
        title_path=["第二章 记分分值"],
        page=3,
        page_end=4,
        type="text",
        content=content,
        kind=kind,
        table_id=table_id,
        source_url="https://example.gov.cn/163.pdf",
    )
    return RetrievedHit(chunk=chunk, score=0.8, rerank_score=rerank, rank=1)


class _Retr:
    def __init__(self, hits=None):
        self.hits = hits if hits is not None else [_hit()]

    def counts(self):
        return {"vector": 1, "bm25": 1}

    def retrieve(self, query, config="C", top_k=None, city=None, use_rewrite=False):
        return RetrievalTrace(config=config, query=query, vector_hits=[], final_hits=self.hits, fused_hits=self.hits)


class _NoJudge:
    available = False


class _FakeLLM:
    available = True
    provider = "api"
    model = "mock-model"

    def __init__(self, answer="答：一次记6分[1]", chunks=None, fail_after=None):
        self.answer = answer
        self.chunks = chunks
        self.fail_after = fail_after

    def generate(self, query, context):
        return self.answer

    def stream(self, query, context):
        seq = self.chunks if self.chunks is not None else [self.answer[:2], self.answer[2:]]
        for i, c in enumerate(seq):
            if self.fail_after is not None and i >= self.fail_after:
                raise RuntimeError("mid-stream boom")
            yield c


def _client():
    return TestClient(app)


def test_image_ocr_parser_and_selector(tmp_path, monkeypatch):
    settings = get_settings()
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    img_path = raw / "images" / "sample.png"
    Image.new("RGB", (120, 40), "white").save(img_path)
    monkeypatch.setattr(settings, "raw_dir", raw)

    def fake_ocr(self, img):
        assert img.ndim == 3 and img.shape[2] == 3
        return [
            ([0, 0, 200, 30], "第一条 机动车驾驶证记分周期为十二个月。", 0.99),
            ([0, 40, 200, 70], "第十条 一次记6分。", 0.95),
        ]

    monkeypatch.setattr(ScanPdfOcr, "_ocr_ndarray", fake_ocr)
    doc = DocumentMeta(doc_id="uploads__sample", title="图片样张", type="scan", file="images/sample.png")
    assert isinstance(select_parsers(doc)[0], ImageOcrParser)
    blocks = ImageOcrParser().parse(doc)
    assert blocks and all(b.kind == "ocr" and b.page == 1 for b in blocks)
    assert any("记分周期" in b.content for b in blocks)
    assert _detect_upload_type(img_path) == "scan"


def test_gbk_html_upload_detection_and_parser(tmp_path, monkeypatch):
    html = '<html><head><meta charset="gbk"><title>测试网页</title></head><body><div class="content"><p>第一条 机动车登记应当提交身份证明。</p></div></body></html>'
    path = tmp_path / "gbk.html"
    path.write_bytes(html.encode("gbk"))
    assert _detect_upload_type(path) == "web"
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "gbk.html").write_bytes(path.read_bytes())
    settings = get_settings()
    monkeypatch.setattr(settings, "raw_dir", raw)
    doc = DocumentMeta(doc_id="web__gbk", title="测试网页", type="web", file="gbk.html")
    blocks = HtmlParser().parse(doc)
    joined = "\n".join(b.content for b in blocks)
    assert "机动车登记应当提交身份证明" in joined


def test_unified_error_envelopes():
    client = _client()
    r = client.get("/ingest/not-exist-job")
    assert r.status_code == 404
    body = r.json()
    assert body["code"] == "NOT_FOUND" and "message" in body and "detail" in body

    r2 = client.post("/chat", json={"query": "   "})
    assert r2.status_code == 422
    b2 = r2.json()
    assert b2["code"] == "VALIDATION_ERROR" and "query" in b2["message"]

    r3 = client.post("/ingest/upload", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r3.status_code == 422 and r3.json()["code"] == "UNPROCESSABLE_ENTITY"


def test_upload_rejects_incompatible_doc_type():
    client = _client()
    r = client.post(
        "/ingest/upload",
        files={"file": ("not-a-pdf.pdf", b"%PDF-broken", "application/pdf")},
        data={"doc_type": "table"},
    )
    assert r.status_code == 422
    assert "不兼容" in r.json()["message"]


def test_citation_includes_modality_metadata():
    hit = _hit(kind="table", table_id="doc__t1")
    _, citations = build_context([hit])
    assert citations[0].kind == "table" and citations[0].table_id == "doc__t1"


def test_json_and_stream_self_refusal_consistent(monkeypatch):
    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: _Retr())
    monkeypatch.setattr(chat_api, "_get_judges", lambda: _NoJudge())
    monkeypatch.setattr(chat_api, "log_request", lambda payload: None)
    monkeypatch.setattr(chat_api, "LLMClient", lambda: _FakeLLM(answer=REFUSAL_MESSAGE, chunks=["资料中", "未找到相关内容。"]))
    client = _client()
    j = client.post("/chat", json={"query": "文档外问题", "mode": "json"}).json()
    assert j["refused"] is True and j["hit"] is False
    assert j["generation_source"] == "llm_refusal" and j["llm_provider"] == "api" and j["llm_model"] == "mock-model"

    with client.stream("POST", "/chat", json={"query": "文档外问题", "mode": "stream"}) as r:
        text = "".join(r.iter_text())
    assert "event: references" in text and "event: done" in text
    import json as _json

    done_line = [ln for ln in text.splitlines() if ln.startswith("data: ")][-1]
    done = _json.loads(done_line[6:])
    assert done["refused"] is True and done["hit"] is False and done["generation_source"] == "llm_refusal"
    assert done["llm_provider"] == "api" and done["llm_model"] == "mock-model"
    assert text.count("资料中") >= 1


def test_stream_emits_error_event_on_interruption(monkeypatch):
    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: _Retr())
    monkeypatch.setattr(chat_api, "_get_judges", lambda: _NoJudge())
    monkeypatch.setattr(chat_api, "log_request", lambda payload: None)
    monkeypatch.setattr(chat_api, "LLMClient", lambda: _FakeLLM(chunks=["部分答案", "后半"], fail_after=1))
    client = _client()
    with client.stream("POST", "/chat", json={"query": "记分周期", "mode": "stream"}) as r:
        text = "".join(r.iter_text())
    assert "event: error" in text and "event: done" in text
    assert "STREAM_INTERRUPTED" in text and "生成中断" in text


def test_llm_config_switch_api_and_restore(tmp_path, monkeypatch):
    settings = get_settings()
    cfg_path = tmp_path / "llm_config.json"
    fields = {
        "llm_config_path": cfg_path,
        "llm_provider": "local",
        "llm_base_url": "http://localhost:11434/v1",
        "llm_model": "qwen3.5-9b",
        "llm_api_key": "ollama",
        "local_llm_base_url": "http://localhost:11434/v1",
        "local_llm_model": "qwen3.5-9b",
        "local_llm_api_key": "ollama",
        "api_llm_base_url": "https://api.openai.com/v1",
        "api_llm_model": "gpt-4o-mini",
        "api_llm_api_key": "",
    }
    for k, v in fields.items():
        monkeypatch.setattr(settings, k, v)
    monkeypatch.setattr(
        LLMClient,
        "ping_values",
        staticmethod(lambda base_url, model, api_key, timeout=60.0: (True, f"OK {model}")),
    )
    client = _client()

    # API 模式必须填写 key
    bad = client.put("/api/llm/config", json={"provider": "api", "base_url": "https://api.example.com/v1", "model": "gpt-x"})
    assert bad.status_code == 422 and "API Key" in bad.json()["message"]

    secret = "sk-test-1234567890-secret"
    res = client.put(
        "/api/llm/config",
        json={
            "provider": "api",
            "base_url": "https://api.example.com/v1",
            "model": "gpt-x",
            "api_key": secret,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True and body["config"]["provider"] == "api"
    assert body["connection"]["ok"] is True
    assert secret not in res.text  # 响应只返回掩码
    assert settings.llm_provider == "api" and settings.llm_model == "gpt-x"
    assert settings.llm_base_url == "https://api.example.com/v1"
    assert settings.llm_api_key == secret
    saved = cfg_path.read_text(encoding="utf-8")
    assert '"provider": "api"' in saved and secret in saved

    get_res = client.get("/api/llm/config")
    assert secret not in get_res.text and get_res.json()["profiles"]["api"]["has_key"] is True

    # 切回本地，API 配置保留（再切回 API 可不重新填 key）
    back = client.put("/api/llm/config", json={"provider": "local"})
    assert back.status_code == 200 and back.json()["config"]["provider"] == "local"
    assert settings.llm_provider == "local" and settings.llm_base_url.endswith(":11434/v1")
    assert back.json()["config"]["profiles"]["api"]["has_key"] is True
    assert back.json()["config"]["profiles"]["api"]["model"] == "gpt-x"

    test_res = client.post("/api/llm/test", json={"provider": "api", "api_key": ""})
    assert test_res.status_code == 200 and test_res.json()["ok"] is True
    assert test_res.json()["model"] == "gpt-x"

    # 非法 URL / 空白 model 由 schema 统一 422
    bad2 = client.put("/api/llm/config", json={"provider": "local", "base_url": "ftp://x", "model": "m"})
    assert bad2.status_code == 422 and bad2.json()["code"] == "VALIDATION_ERROR"


def test_judge_evidence_cache_key_changes_with_provider(monkeypatch):
    class RecLLM:
        available = True

        def __init__(self):
            self.calls = 0

        def chat_messages(self, messages, temperature=0.0, max_tokens=None):
            self.calls += 1
            return '{"verdict":"supported","reason":"记6分"}'

    from types import SimpleNamespace
    from app.generation.judge import LLMJudges

    st = SimpleNamespace(
        llm_judge_enabled=True, llm_judge_max_hits=5, llm_faithfulness_enabled=False,
        llm_provider="local", llm_base_url="http://localhost:11434/v1", llm_model="qwen3.5-9b",
    )
    llm = RecLLM()
    j = LLMJudges(llm=llm, settings=st)
    hits = [_hit()]
    j.evidence("闯红灯扣几分", hits)
    j.evidence("闯红灯扣几分", hits)
    assert llm.calls == 1
    st.llm_provider = "api"
    st.llm_base_url = "https://api.example.com/v1"
    j.evidence("闯红灯扣几分", hits)
    assert llm.calls == 2
