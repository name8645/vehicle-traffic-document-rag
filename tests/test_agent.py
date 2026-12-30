"""LangGraph 可选编排层测试（未安装 requirements-agent.txt 时整体跳过，不影响主线 pytest）。"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langgraph")

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import graph as graph_mod
from app.agent.graph import MAX_TOOL_ROUNDS, build_graph
from app.agent.llm_adapter import RagChatModel
from app.agent.tools import TOOLS, TOOLS_BY_NAME, hybrid_retrieve
from app.generation.llm import LLMClient
from app.generation.refusal import refusal_response
from app.main import app
from app.schemas import Chunk, RetrievalTrace, RetrievedHit


def _hit(cid="c_agent_1", score=0.85, rerank=6.5, content="闯红灯（不按交通信号灯指示通行）一次记6分。") -> RetrievedHit:
    return RetrievedHit(
        chunk=Chunk(
            chunk_id=cid,
            doc_id="text__163_jifen",
            title="道路交通安全违法行为记分管理办法",
            title_path=["附件"],
            page=2,
            type="text",
            content=content,
            source_url="https://example.gov.cn/163.pdf",
        ),
        score=score,
        rerank_score=rerank,
        rank=1,
    )


class FakeRetriever:
    def __init__(self, hits=None, vector_score=0.85):
        self.hits = [_hit()] if hits is None else hits
        self.vector_score = vector_score

    def counts(self):
        return {"vector": 1396, "bm25": 1396}

    def retrieve(self, query, config="C", top_k=5, city=None, use_rewrite=False):
        h = self.hits[:top_k] if self.hits else []
        return RetrievalTrace(
            config=config,
            query=query,
            vector_hits=[h[0].model_copy(update={"score": self.vector_score})] if h else [],
            bm25_hits=h,
            fused_hits=h,
            final_hits=h,
        )


class FakeToolModel:
    """按队列返回预设 AIMessage 的假工具模型，验证真实图节点执行工具。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.seen_messages = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages, **kwargs):
        self.seen_messages.append(list(messages))
        if self.responses:
            return self.responses.pop(0)
        return AIMessage(content="无需更多工具")


class FakeLLM:
    def __init__(self, available=True, answer="闯红灯一次记6分 [1]"):
        self.available = available
        self.provider = "local"
        self.model = "fake-qwen"
        self.answer = answer
        self.generate_calls = 0
        self.settings = type("S", (), {"llm_api_key": "ollama" if available else "", "llm_api_fallback_to_local": False})()

    def generate(self, query, context):
        self.generate_calls += 1
        return self.answer

    def stream(self, query, context):
        self.generate_calls += 1
        for i in range(0, len(self.answer), 4):
            yield self.answer[i : i + 4]


@pytest.fixture(autouse=True)
def _patch_tool_retriever(monkeypatch):
    import app.agent.tools as tools_mod

    monkeypatch.setattr(tools_mod, "HybridRetriever", lambda: FakeRetriever())
    monkeypatch.setattr("app.api.chat.log_request", lambda payload: None)
    monkeypatch.setattr("app.agent.graph.get_default_judges", lambda: type("J", (), {"available": False})())
    yield


def test_graph_compiles():
    compiled = build_graph().compile()
    names = set(compiled.get_graph().nodes.keys())
    assert {"router", "call_tools", "decide", "generate"}.issubset(names)
    assert compiled.get_graph().edges


def test_two_tools_registered():
    assert set(TOOLS_BY_NAME) == {"hybrid_retrieve", "compare_articles"}
    assert len(TOOLS) == 2
    for t in TOOLS:
        assert callable(t.invoke) and t.name == t.name.strip() and bool(t.description)


def test_hybrid_retrieve_returns_citations():
    raw = hybrid_retrieve.invoke({"query": "闯红灯扣几分"})
    data = json.loads(raw)
    assert data["citations"] and data["confidence"] >= 0
    assert "signal" in data and "context" in data
    # 独立 Tool 对象也可通过 @tool 入口正常执行 compare_articles
    both = json.loads(TOOLS_BY_NAME["compare_articles"].invoke({"query_a": "闯红灯", "query_b": "超速50%"}))
    assert "a" in both and "b" in both


def test_refusal_path_skips_generate():
    llm = FakeLLM(available=True)
    model = FakeToolModel([AIMessage(content="", tool_calls=[{"name": "hybrid_retrieve", "args": {"query": "火星车牌"}, "id": "tc1"}])])
    import app.agent.tools as tools_mod

    tools_mod.HybridRetriever = lambda: FakeRetriever(hits=[], vector_score=0.05)
    state = build_graph(llm_factory=lambda: llm, model_factory=lambda c: model).compile().invoke(
        {"query": "火星上的交通罚款是多少", "config": "C", "top_k": 5, "mode": "json"}
    )
    assert state["refused"] is True and state["answer"] == refusal_response()
    assert llm.generate_calls == 0


def test_no_api_key_degrades(monkeypatch):
    import app.agent.tools as tools_mod

    monkeypatch.setattr(tools_mod, "HybridRetriever", lambda: FakeRetriever())
    monkeypatch.setattr("app.agent.graph.LLMClient", lambda: FakeLLM(available=False))
    # 构造真实图（llm_factory 默认读 graph.LLMClient），接口层也走同一图
    client = TestClient(app)
    r = client.post("/agent/chat", json={"query": "闯红灯扣几分", "mode": "json", "config": "C"})
    assert r.status_code == 200
    body = r.json()
    assert body["degraded"] is True and body["refused"] is False
    assert body["citations"] and "降级模式" in body["answer"]
    assert body["steps"] and body["tool_calls"]


def test_tool_round_limit(monkeypatch):
    # 证据持续不足时才会继续下一轮，故模拟每轮合并后无有效命中，验证 MAX_TOOL_ROUNDS 硬上限
    _orig_merge = graph_mod._merge_context

    def _empty_merge(traces, query, config, top_k, attachment_hits):
        trace, hits, citations, context = _orig_merge(traces, query, config, top_k, attachment_hits)
        return trace, [], citations, context

    monkeypatch.setattr(graph_mod, "_merge_context", _empty_merge)
    llm = FakeLLM(available=True)
    model = FakeToolModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "hybrid_retrieve", "args": {"query": "闯红灯"}, "id": f"tc_{i}"}],
            )
            for i in range(10)
        ]
    )
    final = build_graph(llm_factory=lambda: llm, model_factory=lambda c: model).compile().invoke(
        {"query": "闯红灯扣几分", "config": "C", "top_k": 5, "mode": "json"}
    )
    assert final["tool_round"] == MAX_TOOL_ROUNDS
    assert len(final["tool_calls"]) <= MAX_TOOL_ROUNDS
    assert model.responses  # 模型仍在请求工具，但图按上限正常终止
    assert final["answer"] and final["refused"] is False


def test_adapter_sends_tools_and_preserves_tool_messages():
    calls = []

    class FakeClient:
        model = "fake"
        provider = "local"

        def chat_message(self, messages, temperature=0.0, max_tokens=None, tools=None, tool_choice=None):
            calls.append({"messages": messages, "tools": tools})
            if len(calls) == 1:
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "hybrid_retrieve", "arguments": '{"query":"闯红灯"}'}}],
                }
            return {"role": "assistant", "content": "资料已足够"}

    m = RagChatModel(client=FakeClient()).bind_tools(TOOLS)
    first = m.invoke("闯红灯扣几分")
    assert first.tool_calls and first.tool_calls[0]["name"] == "hybrid_retrieve"
    assert calls[0]["tools"] and calls[0]["tools"][0]["function"]["name"] == "hybrid_retrieve"

    followup = m.invoke([
        HumanMessage(content="闯红灯扣几分"),
        first,
        ToolMessage(content='{"ok":1}', tool_call_id="c1"),
    ])
    assert followup.content == "资料已足够"
    roles = [x["role"] for x in calls[1]["messages"]]
    assert "assistant" in roles and "tool" in roles
    assistant_tc = next(x for x in calls[1]["messages"] if x["role"] == "assistant")["tool_calls"]
    assert assistant_tc[0]["id"] == "c1"
    assert any(x.get("tool_call_id") == "c1" for x in calls[1]["messages"])


def test_invalid_tool_name_falls_back_and_api_json_sse_contract(monkeypatch):
    import app.agent as agent_pkg

    class ModelSeq:
        def __init__(self):
            self.n = 0

        def bind_tools(self, tools):
            return self

        def invoke(self, messages, **kwargs):
            self.n += 1
            if self.n == 1:
                return AIMessage(content="", tool_calls=[{"name": "not_a_tool", "args": {}, "id": "bad1"}])
            # 第二轮还有一条 assistant 回复即可（不会执行新工具），用 tool_calls 再测一次也行
            return AIMessage(content="工具结果已足够，无需继续调用")

    model = ModelSeq()
    llm = FakeLLM(available=True, answer="一次记6分 [1]")
    monkeypatch.setattr(agent_pkg, "build_graph", lambda: build_graph(llm_factory=lambda: llm, model_factory=lambda c: model))

    client = TestClient(app)
    r = client.post("/agent/chat", json={"query": "闯红灯扣几分", "mode": "json", "config": "C"})
    assert r.status_code == 200
    body = r.json()
    for k in ("answer", "citations", "hit", "refused", "steps", "tool_calls", "trace_id"):
        assert k in body
    assert body["generation_source"] == "llm"
    assert any(tc.get("status") == "fallback" for tc in body["tool_calls"])

    with client.stream("POST", "/agent/chat", json={"query": "闯红灯扣几分", "mode": "stream", "config": "C"}) as rs:
        assert rs.status_code == 200
        assert rs.headers["content-type"].startswith("text/event-stream")
        text = "".join(rs.iter_text())
    events = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("event: ")]
    assert events[0] == "references" and "delta" in events and events[-1] == "done"
    assert "一次记6分" in text


def test_agent_index_not_ready_503_and_invalid_request_422(monkeypatch):
    import app.agent.tools as tools_mod

    class Empty:
        def counts(self):
            return {"vector": 0, "bm25": 0}

    monkeypatch.setattr(tools_mod, "HybridRetriever", lambda: Empty())
    monkeypatch.setattr("app.agent.graph.LLMClient", lambda: FakeLLM(available=False))
    client = TestClient(app)
    r = client.post("/agent/chat", json={"query": "闯红灯", "mode": "json"})
    assert r.status_code == 503 and r.json()["code"] == "INDEX_NOT_READY"
    assert client.post("/agent/chat", json={"query": "   "}).status_code == 422
    assert client.post("/agent/chat", json={"query": "闯红灯", "attachment_ids": ["nonexistent"]}).status_code == 404


def test_index_not_ready_503_when_llm_available_and_context_capped(monkeypatch):
    import app.agent.tools as tools_mod

    class Empty:
        def counts(self):
            return {"vector": 0, "bm25": 0}

    monkeypatch.setattr(tools_mod, "HybridRetriever", lambda: Empty())
    llm = FakeLLM(available=True)
    model = FakeToolModel(
        [AIMessage(content="", tool_calls=[{"name": "hybrid_retrieve", "args": {"query": "闯红灯"}, "id": "t1"}])]
    )
    import app.agent as agent_pkg

    monkeypatch.setattr(agent_pkg, "build_graph", lambda: build_graph(llm_factory=lambda: llm, model_factory=lambda c: model))
    r = TestClient(app).post("/agent/chat", json={"query": "闯红灯", "mode": "json"})
    assert r.status_code == 503 and r.json()["code"] == "INDEX_NOT_READY"


def test_missing_optional_dependency_returns_503_without_affecting_chat(monkeypatch):
    import app.api.agent as agent_api

    real_find_spec = agent_api.importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name in ("langchain_core", "langgraph"):
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(agent_api.importlib.util, "find_spec", fake_find_spec)
    client = TestClient(app)
    r = client.post("/agent/chat", json={"query": "闯红灯", "mode": "json"})
    assert r.status_code == 503 and r.json()["code"] == "AGENT_DEPENDENCY_MISSING"
    # 依赖缺失不影响 /health 与原路由挂载
    assert client.get("/health").status_code == 200


def test_merged_context_respects_top_k(monkeypatch):
    import app.agent.tools as tools_mod

    hits = [_hit(cid=f"c_{i}", rerank=10.0 - i, content=f"第{i}条内容") for i in range(5)]
    monkeypatch.setattr(tools_mod, "HybridRetriever", lambda: FakeRetriever(hits=hits))
    llm = FakeLLM(available=True)
    model = FakeToolModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "hybrid_retrieve", "args": {"query": f"子问题{i}"}, "id": f"t{i}"} for i in range(2)],
            )
        ]
    )
    state = build_graph(llm_factory=lambda: llm, model_factory=lambda c: model).compile().invoke(
        {"query": "对比两个问题", "config": "C", "top_k": 3, "mode": "json"}
    )
    kb_count = sum(1 for h in state["hits"] if h.chunk.doc_id != "attachment")
    assert kb_count <= 3 and len(state["citations"]) == kb_count


def test_compiled_graph_is_cached():
    import app.agent as agent_pkg

    assert agent_pkg.get_compiled_graph() is agent_pkg.get_compiled_graph()


def test_no_forced_second_tool_round_when_evidence_sufficient():
    """证据覆盖充分时不再强制第 2 轮空问模型，省掉一次 LLM 往返。"""
    llm = FakeLLM(available=True)
    model = FakeToolModel(
        [AIMessage(content="", tool_calls=[{"name": "hybrid_retrieve", "args": {"query": "闯红灯记分"}, "id": "t1"}])]
    )
    state = build_graph(llm_factory=lambda: llm, model_factory=lambda c: model).compile().invoke(
        {"query": "闯红灯扣几分", "config": "C", "top_k": 5, "mode": "json"}
    )
    assert state["tool_round"] == 1
    assert len(model.seen_messages) == 1
    assert any("跳过冗余确认轮" in s for s in state["steps"])


def test_agent_sse_streams_multiple_token_deltas(monkeypatch):
    """流式 Agent 先发 references 再逐块发 delta，而非全文一次性吐出。"""
    stream_llm = FakeLLM(available=True, answer="闯红灯一次记6分，依据第163号令 [1]。")
    monkeypatch.setattr("app.api.agent.LLMClient", lambda: stream_llm)
    client = TestClient(app)
    with client.stream("POST", "/agent/chat", json={"query": "闯红灯扣几分", "mode": "stream", "config": "C"}) as rs:
        assert rs.status_code == 200
        text = "".join(rs.iter_text())
    events = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("event: ")]
    deltas = []
    cur_event = ""
    for ln in text.splitlines():
        if ln.startswith("event: "):
            cur_event = ln[7:]
        elif ln.startswith("data: ") and cur_event == "delta":
            deltas.append(json.loads(ln[6:]).get("text", ""))
    assert len(deltas) > 1
    assert events.count("delta") == len(deltas)
    assert events[0] == "references" and events[-1] == "done"
    assert "闯红灯一次记6分" in "".join(deltas)
