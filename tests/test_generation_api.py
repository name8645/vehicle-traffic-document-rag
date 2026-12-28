"""生成层与 API 接口测试（不依赖真实模型与外部 LLM）。"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.generation.citations import build_context, format_citations
from app.generation.llm import LLMClient, fallback_answer
from app.generation.prompts import PROMPT_VERSION, REFUSAL_MESSAGE, SYSTEM_PROMPT
from app.main import app
from app.retrieval.hybrid import HybridRetriever
from app.schemas import Chunk, RetrievalTrace, RetrievedHit


def _hit(cid="c1", score=0.8, content="机动车驾驶证记分周期为十二个月，满分为12分。", rerank=None) -> RetrievedHit:
    chunk = Chunk(
        chunk_id=cid,
        doc_id="text__163_jifen",
        title="道路交通安全违法行为记分管理办法（公安部令第163号）",
        title_path=["第三章 记分执行"],
        page=3,
        type="text",
        content=content,
        source_url="https://example.gov.cn/163.pdf",
    )
    return RetrievedHit(chunk=chunk, score=score, rerank_score=rerank, rank=1)


class FakeRetriever:
    def __init__(self, hits=None, confidence=0.8):
        self.hits = hits if hits is not None else [_hit()]
        self.confidence = confidence

    def counts(self):
        return {"vector": 1, "bm25": 1}

    def retrieve(self, query, config="C", top_k=None, city=None, use_rewrite=False):
        vec = [RetrievedHit(chunk=self.hits[0].chunk, score=self.confidence)] if self.hits else []
        return RetrievalTrace(
            config=config,
            query=query,
            vector_hits=vec,
            final_hits=self.hits,
            fused_hits=self.hits,
        )


def test_build_context_and_fallback():
    hit = _hit()
    context, citations = build_context([hit])
    assert "[1]" in context and "第3页" in context and "text__163_jifen" in context
    assert citations[0].index == 1 and citations[0].doc_id == "text__163_jifen"
    assert citations[0].source_url.endswith("163.pdf")
    answer = fallback_answer([hit], citations)
    assert "降级模式" in answer and "记分周期" in answer and "https://example.gov.cn/163.pdf" in answer
    assert "第3页" in format_citations(citations)


def test_prompt_constraints_and_version():
    assert PROMPT_VERSION == "v1.1"
    assert "只能依据【资料】" in SYSTEM_PROMPT
    assert "引用编号" in SYSTEM_PROMPT
    assert "限制条件" in SYSTEM_PROMPT and "减半" in SYSTEM_PROMPT
    assert "限制条件：" in SYSTEM_PROMPT
    assert "资料中未找到相关内容" in REFUSAL_MESSAGE


def test_llm_payload_is_zero_temperature():
    client = LLMClient()
    payload = client._payload("问题", "资料", False)
    assert payload["temperature"] == 0.0 and payload["stream"] is False


def _patch_retriever(monkeypatch, fake):
    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: fake)
    monkeypatch.setattr(chat_api, "log_request", lambda payload: None)


def test_health_endpoint():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"ok", "degraded"}
    assert "vector" in body["index_counts"] and "bm25" in body["index_counts"]


def test_chat_validation_error():
    client = TestClient(app)
    assert client.post("/chat", json={"query": ""}).status_code == 422


def test_chat_index_not_ready_returns_503(monkeypatch):
    class Empty:
        def counts(self):
            return {"vector": 0, "bm25": 0}

    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: Empty())
    client = TestClient(app)
    r = client.post("/chat", json={"query": "记分周期", "mode": "json"})
    assert r.status_code == 503
    assert r.json()["code"] == "INDEX_NOT_READY"


def test_chat_json_degraded_fallback(monkeypatch):
    _patch_retriever(monkeypatch, FakeRetriever())
    monkeypatch.setattr(chat_api, "LLMClient", lambda: type("L", (), {"available": False})())
    client = TestClient(app)
    r = client.post("/chat", json={"query": "记分周期是多长？", "mode": "json"})
    assert r.status_code == 200
    body = r.json()
    assert body["degraded"] is True and body["hit"] is True and body["refused"] is False
    assert body["citations"] and "记分周期" in body["answer"]


def test_chat_refuses_low_confidence(monkeypatch):
    _patch_retriever(monkeypatch, FakeRetriever(confidence=0.10))
    client = TestClient(app)
    r = client.post("/chat", json={"query": "火星上的车牌规则是什么？", "mode": "json"})
    body = r.json()
    assert body["refused"] is True and body["hit"] is False
    assert body["answer"] == REFUSAL_MESSAGE


def test_chat_refusal_uses_rerank_signal_when_present(monkeypatch):
    # C 配置：top1 重排分低于阈值 → 拒答，即使向量余弦很高
    _patch_retriever(monkeypatch, FakeRetriever(hits=[_hit(rerank=-1.5)], confidence=0.85))
    client = TestClient(app)
    body = client.post("/chat", json={"query": "火星车牌规则", "mode": "json"}).json()
    assert body["refused"] is True
    # 反之：重排分高则放行，不受向量余弦偏低影响
    _patch_retriever(monkeypatch, FakeRetriever(hits=[_hit(rerank=5.0)], confidence=0.30))
    body2 = client.post("/chat", json={"query": "记分周期多长", "mode": "json"}).json()
    assert body2["refused"] is False


def test_chat_stream_event_order(monkeypatch):
    _patch_retriever(monkeypatch, FakeRetriever())
    monkeypatch.setattr(chat_api, "LLMClient", lambda: type("L", (), {"available": False})())
    client = TestClient(app)
    with client.stream("POST", "/chat", json={"query": "记分周期", "mode": "stream"}) as r:
        assert r.status_code == 200
        text = "".join(r.iter_text())
    events = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("event: ")]
    assert events[0] == "references" and events[-1] == "done"
    assert "delta" in events


def test_eval_missing_set_returns_404(monkeypatch):
    from app.api import eval as eval_api

    def boom(path=None):
        raise FileNotFoundError("评测集不存在")

    monkeypatch.setattr(eval_api, "load_eval_set", boom)
    client = TestClient(app)
    r = client.post("/eval", json={"configs": ["A"]})
    assert r.status_code == 404


def test_ingest_rejects_path_traversal():
    client = TestClient(app)
    r = client.post("/ingest", json={"path": "../../README.md"})
    assert r.status_code == 400
