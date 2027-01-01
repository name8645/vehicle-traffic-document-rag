"""MS0 阶段 0 回归：命中句引用窗口 matched_quote 与拒答引用隔离。"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.generation.citations import (
    MATCHED_QUOTE_MAX_CHARS,
    build_context,
    refine_matched_quotes,
    select_matched_quote,
    separate_refusal_citations,
)
from app.generation.prompts import REFUSAL_MESSAGE
from app.main import app
from app.schemas import Citation, Chunk, RetrievalTrace, RetrievedHit

client = TestClient(app)


def _hit(content: str, score: float = 0.8, rerank: float = 0.95) -> RetrievedHit:
    chunk = Chunk(
        chunk_id="c_quote_1",
        doc_id="text__quote",
        title="引用窗口测试文档",
        title_path=["第一条"],
        page=7,
        type="text",
        content=content,
        source_url="https://example.gov.cn/quote.pdf",
    )
    return RetrievedHit(chunk=chunk, score=score, rerank_score=rerank, rank=1)


class _Retr:
    def __init__(self, hits):
        self.hits = hits

    def counts(self):
        return {"vector": 1, "bm25": 1}

    def retrieve(self, query, config="C", top_k=5, city=None, use_rewrite=False):
        return RetrievalTrace(
            config=config,
            query=query,
            vector_hits=[RetrievedHit(chunk=h.chunk, score=0.8) for h in self.hits],
            final_hits=self.hits,
            fused_hits=self.hits,
        )


class _NoJudge:
    def check(self, *args, **kwargs):
        return None


class _LLM:
    def __init__(self, answer: str, chunks: list[str] | None = None):
        self.answer = answer
        self.chunks = chunks if chunks is not None else [answer]
        self.provider = "local"
        self.model = "qwen3.5-9b"
        self.available = True

    def generate(self, query, context):
        return self.answer

    def stream(self, query, context):
        yield from self.chunks


def _patch_chat(monkeypatch, hits, llm):
    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: _Retr(hits))
    monkeypatch.setattr(chat_api, "_get_judges", lambda: _NoJudge())
    monkeypatch.setattr(chat_api, "log_request", lambda payload: None)
    monkeypatch.setattr(chat_api, "LLMClient", lambda: llm)


def _sse_events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        ev, data = "", ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
        if ev and data:
            out.append((ev, json.loads(data)))
    return out


def test_matched_quote_locates_late_supporting_sentence():
    filler = "机动车驾驶证申领和使用规定总则说明。行政区域与办理机构职责划分。" * 8
    content = filler + "复核期限：当事人对认定有异议的，应当自收到认定书之日起三日内提出书面复核申请。"
    _, citations = build_context([_hit(content)], query="复核期限是几天？")
    c = citations[0]
    assert "复核期限" not in c.excerpt  # 旧 240 字开头摘录确实错过支撑句
    assert "三日内" in c.matched_quote
    assert "复核期限" in c.matched_quote
    assert len(c.matched_quote) <= MATCHED_QUOTE_MAX_CHARS


def test_matched_quote_answer_refinement_and_short_or_long_sentence():
    filler = "编号登记及常规管理事项说明。" * 12
    content = filler + "饮酒后驾驶机动车的，处暂扣六个月机动车驾驶证，并处一千元以上二千元以下罚款。"
    hit = _hit(content)
    _, citations = build_context([hit], query="饮酒后驾车")
    refined = refine_matched_quotes(citations, [hit], query="饮酒后驾车", answer="暂扣六个月机动车驾驶证[1]")
    assert "暂扣六个月" in refined[0].matched_quote
    assert len(refined[0].matched_quote) <= MATCHED_QUOTE_MAX_CHARS
    assert select_matched_quote("短句。", query="短句") == "短句。"
    long_sentence = "说明：" + ("孔径测量与校准要求。" * 60) + "应急电源维护周期为37天。"
    quote = select_matched_quote(long_sentence, query="应急电源维护周期")
    assert len(quote) <= MATCHED_QUOTE_MAX_CHARS and "37天" in quote


def test_separate_refusal_citations():
    _, citations = build_context([_hit("示例条款内容。")])
    visible, nearby = separate_refusal_citations(citations, False)
    assert visible == citations and nearby == []
    visible, nearby = separate_refusal_citations(citations, True)
    assert visible == [] and nearby == citations


def test_chat_json_refusal_hides_citations(monkeypatch):
    content = "参考性条文：驾驶证有效期分为六年、十年和长期。"
    _patch_chat(monkeypatch, [_hit(content, rerank=0.2)], _LLM(REFUSAL_MESSAGE))
    resp = client.post("/chat", json={"query": "珠穆朗玛峰海拔多少米", "mode": "json"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True and body["citations"] == []
    assert len(body["nearby_unadopted_hits"]) == 1


def test_chat_sse_refusal_references_empty(monkeypatch):
    _patch_chat(monkeypatch, [_hit("参考性条文：记分周期十二个月。", rerank=0.2)], _LLM(REFUSAL_MESSAGE))
    with client.stream("POST", "/chat", json={"query": "库外问题", "mode": "stream"}) as r:
        events = _sse_events("".join(r.iter_text()))
    refs = [d for ev, d in events if ev == "references"]
    assert refs and refs[0]["citations"] == []
    assert len(refs[0]["nearby_unadopted_hits"]) == 1
    done = [d for ev, d in events if ev == "done"][-1]
    assert done["refused"] is True and done["citations"] == []


def test_chat_json_self_refusal_hides_citations(monkeypatch):
    _patch_chat(monkeypatch, [_hit("参考性条文：记分周期十二个月。")], _LLM(REFUSAL_MESSAGE))
    resp = client.post("/chat", json={"query": "记分周期多久", "mode": "json"})
    body = resp.json()
    assert body["generation_source"] == "llm_refusal"
    assert body["refused"] is True and body["citations"] == []
    assert body["nearby_unadopted_hits"]


def test_chat_sse_self_refusal_clears_initial_references(monkeypatch):
    _patch_chat(
        monkeypatch,
        [_hit("参考性条文：记分周期十二个月。")],
        _LLM(REFUSAL_MESSAGE, chunks=["资料中", "未找到相关内容。"]),
    )
    with client.stream("POST", "/chat", json={"query": "记分周期多久", "mode": "stream"}) as r:
        events = _sse_events("".join(r.iter_text()))
    refs = [d for ev, d in events if ev == "references"]
    assert len(refs) >= 2 and refs[0]["citations"] and refs[-1]["citations"] == []
    done = [d for ev, d in events if ev == "done"][-1]
    assert done["refused"] is True and done["citations"] == []


def test_chat_json_citation_contains_matched_quote(monkeypatch):
    filler = "交通管理一般规定说明。" * 18
    content = filler + "机动车驾驶证有效期分为六年、十年和长期。"
    _patch_chat(
        monkeypatch,
        [_hit(content)],
        _LLM("机动车驾驶证有效期分为六年、十年和长期。[1]"),
    )
    resp = client.post("/chat", json={"query": "驾驶证有效期分为哪几种", "mode": "json"})
    body = resp.json()
    assert body["refused"] is False and body["citations"]
    assert "六年" in body["citations"][0]["matched_quote"]
    assert len(body["citations"][0]["matched_quote"]) <= MATCHED_QUOTE_MAX_CHARS
