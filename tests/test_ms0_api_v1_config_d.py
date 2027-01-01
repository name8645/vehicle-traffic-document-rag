"""MS0 阶段 0 回归：/api/v1 统一前缀兼容与配置 D 零增益弃用标注。"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.generation.prompts import REFUSAL_MESSAGE
from app.main import app
from app.retrieval.query_rewrite import CONFIG_D_NOTE
from app.schemas import Chunk, RetrievalTrace, RetrievedHit

client = TestClient(app)


class _Retr:
    def counts(self):
        return {"vector": 1, "bm25": 1}

    def retrieve(self, query, config="C", top_k=5, city=None, use_rewrite=False):
        chunk = Chunk(
            chunk_id="c_v1_1",
            doc_id="text__v1",
            title="版本兼容测试文档",
            title_path=["第一条"],
            page=1,
            type="text",
            content="机动车驾驶证有效期分为六年、十年和长期。",
            source_url="https://example.gov.cn/v1.pdf",
        )
        hit = RetrievedHit(chunk=chunk, score=0.9, rerank_score=0.95, rank=1)
        return RetrievalTrace(
            config=config,
            query=query,
            vector_hits=[RetrievedHit(chunk=chunk, score=0.9)],
            final_hits=[hit],
            fused_hits=[hit],
            rewrite_used=bool(config == "D" or use_rewrite),
        )


class _NoJudge:
    available = False


class _LLM:
    provider = "local"
    model = "qwen3.5-9b"
    available = True

    def generate(self, query, context):
        return "机动车驾驶证有效期分为六年、十年和长期。[1]"

    def stream(self, query, context):
        yield "机动车驾驶证"
        yield REFUSAL_MESSAGE


def test_v1_routes_cover_legacy_contracts():
    paths = app.openapi()["paths"]
    v1 = {p[len("/api/v1") :] for p in paths if p.startswith("/api/v1")}
    normalized = set()
    for p in paths:
        if p.startswith("/api/v1"):
            continue
        q = p[4:] if p.startswith("/api/") else p
        normalized.add(q)
    assert v1 == normalized
    assert {"/chat", "/agent/chat", "/health", "/overview", "/attachments/limits"} <= v1


def test_v1_health_limits_and_overview_match_legacy():
    assert client.get("/api/v1/health").json() == client.get("/health").json()
    assert client.get("/api/v1/attachments/limits").json() == client.get("/api/attachments/limits").json()
    ov = client.get("/api/v1/overview").json()
    assert "0.9398" in ov["config_notes"]["D"]


def test_v1_attachment_lifecycle_with_owner():
    r = client.post(
        "/api/v1/attachments",
        files={"file": ("v1_case.txt", b"v1 owner payload", "text/plain")},
        headers={"X-Owner-Id": "dave"},
    )
    assert r.status_code == 202, r.text
    aid = r.json()["attachment_id"]
    assert len(aid) == 32 and r.json()["owner_id"] == "dave"
    assert client.get(f"/api/v1/attachments/{aid}", headers={"X-Owner-Id": "dave"}).status_code == 200
    assert client.get(f"/api/v1/attachments/{aid}", headers={"X-Owner-Id": "eve"}).status_code == 404
    assert client.delete(f"/api/v1/attachments/{aid}", headers={"X-Owner-Id": "dave"}).status_code == 200


def test_config_d_deprecation_note_in_chat_json_and_sse(monkeypatch):
    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: _Retr())
    monkeypatch.setattr(chat_api, "_get_judges", lambda: _NoJudge())
    monkeypatch.setattr(chat_api, "log_request", lambda payload: None)
    monkeypatch.setattr(chat_api, "LLMClient", lambda: _LLM())

    r_d = client.post("/api/v1/chat", json={"query": "驾驶证有效期", "mode": "json", "config": "D"})
    assert r_d.status_code == 200
    assert "零增益" in r_d.json()["config_note"]

    r_c = client.post("/api/v1/chat", json={"query": "驾驶证有效期", "mode": "json", "config": "C"})
    assert r_c.status_code == 200 and r_c.json()["config_note"] == ""

    with client.stream("POST", "/chat", json={"query": "驾驶证有效期", "mode": "stream", "config": "D"}) as resp:
        text = "".join(resp.iter_text())
    refs = [json.loads(ln[6:]) for ln in text.splitlines() if ln.startswith("data: ")][0]
    assert CONFIG_D_NOTE == refs["config_note"]
