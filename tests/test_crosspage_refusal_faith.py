"""跨页表格合并、拒答 LLM 判官兜底与忠实度判官的单测（不依赖外部 LLM）。"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.evaluator import evaluate
from app.generation.judge import JudgeVerdict, LLMJudges, QualityVerdict
from app.generation.refusal import decide_refusal
from app.ingest.chunker import StructureAwareChunker
from app.ingest.pdf_table import _convert_raw_table, norm_cell
from app.main import app
from app.schemas import Chunk, ParsedBlock, RetrievalTrace, RetrievedHit


def test_chunker_injects_article_heading_across_pages():
    # 复刻 163 号令跨页列表：p4 末尾「第十条…一次记6分」未随 p5 的（六）～（八）项进入同块，
    # 且解析器把（六）当三级标题导致块 title_path 被刷成「第十一条」
    b4 = ParsedBlock(
        doc_id="text__163_jifen", page=4, title="记分办法", kind="text",
        title_path=["第二章  记分分值", "第十条\u00a0 一次记6分", "（五）旧项"],
        content="第十条\u00a0 机动车驾驶人有下列交通违法行为之一，一次记6分：\n（五）驾驶机动车载运危险物品的；",
    )
    b5 = ParsedBlock(
        doc_id="text__163_jifen", page=5, title="记分办法", kind="text",
        title_path=["第二章  记分分值", "第十一条\u00a0 一次记3分", "（一）新项"],
        content="（八）驾驶机动车不按交通信号灯指示通行的；\n第十一条\u00a0 机动车驾驶人有下列交通违法行为之一，一次记3分：\n（一）不按规定车道行驶的。",
    )
    chunks, _ = StructureAwareChunker().chunk([b4, b5], doc_type="text")
    assert len(chunks) == 2  # 不同所属条绝不混块
    red = next(c for c in chunks if "交通信号灯" in c.content)
    assert "第十条" in red.content and "一次记6分" in red.content
    assert "第十一条" not in red.content
    assert any("第十条" in t and "记6分" in t for t in red.title_path)
    assert not any(t.strip().startswith("（") for t in red.title_path)
    assert red.page == 4 and red.page_end == 5
    three = next(c for c in chunks if "一次记3分" in c.content)
    assert three.content.lstrip().startswith("第十一条")


def test_colloquial_normalize_and_relative_chroma_path():
    from pathlib import Path
    from app.retrieval.query_rewrite import normalize_colloquial
    from app.retrieval.vector_store import VectorStore

    q = normalize_colloquial("闯红灯扣几分")
    assert "闯红灯" in q and "不按交通信号灯指示通行" in q and "一次记" in q
    assert normalize_colloquial("驾驶证有效期分为哪几种") == "驾驶证有效期分为哪几种"
    rel = VectorStore()._chroma_path()
    assert not Path(rel).is_absolute()  # 规避 hnswlib 中文绝对路径 mmap 落盘失败


def _chunk(cid: str, content: str, page: int = 1) -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id="doc1", title="测试文档", page=page,
        type="text", content=content, kind="text",
    )


def _trace(hits: list[RetrievedHit], query: str = "q") -> RetrievalTrace:
    return RetrievalTrace(
        config="C", query=query, vector_hits=hits, fused_hits=hits, final_hits=hits
    )


class FakeJudges:
    def __init__(self, verdict_map: dict[str, str] | None = None, available: bool = True, default: str = "unsupported"):
        self.verdict_map = verdict_map or {}
        self._available = available
        self.default = default
        self.calls: list[str] = []

    @property
    def available(self) -> bool:
        return self._available

    def evidence(self, query: str, hits) -> JudgeVerdict:
        self.calls.append(query)
        v = self.verdict_map.get(query, self.default)
        return JudgeVerdict(v, "测试判官")

    def faithfulness(self, query, answer, hits, gold_answer="") -> QualityVerdict:
        return QualityVerdict(score=0.5, relevance=1.0, completeness=0.8)


def test_norm_cell_and_pdf_table_row_conversion():
    assert norm_cell("51\n.") == "5.1"
    assert norm_cell("641b)\n..") == "6.4.1b)"
    assert norm_cell("610\n.") == "6.10"
    raw_p27 = [
        ["检验项目", None, "要求\n章条号", "试验方法\n章条号", "型式\n试验", "生产 致性检验\n一", None],
        [None, None, None, None, None, "例行\n检验", "确认\n检验"],
        ["整车标志", "铭牌", "51\n.", "51\n.", "√", "√", "√"],
        [None, "头盔", "610\n.", "610\n.", "√", "√", "√"],
    ]
    labels, rows, notes = _convert_raw_table(raw_p27)
    assert labels[0] == "检验项目"
    assert labels[-2:] == ["例行检验", "确认检验"]
    assert rows[0][:3] == ["整车标志 / 铭牌", "5.1", "5.1"]
    assert rows[1][0] == "头盔" and rows[1][1] == "6.10"
    assert notes == []


def test_chunker_cross_page_table_splits_with_header_and_real_pages():
    header = "表名：表2 检验项目\n表头：检验项目 | 要求章条号 | 型式试验"
    body = [f"项目{i:02d} | 6.1.{i} | √" for i in range(40)]
    pages = [27] * 10 + [28] * 15 + [29] * 15
    block = ParsedBlock(
        doc_id="doc_gb",
        page=27,
        page_end=29,
        content="\n".join([header.splitlines()[0], header.splitlines()[1]] + body),
        kind="table",
        table_id="doc_gb__t2",
        line_pages=[27, 27] + pages,
    )
    chunker = StructureAwareChunker(max_chars=200)
    chunks, stats = chunker.chunk([block], doc_type="text")
    assert stats.table_chunks == len(chunks) >= 2
    assert all(c.table_id == "doc_gb__t2" for c in chunks)
    assert all(c.content.startswith("表名：表2 检验项目\n表头：检验项目") for c in chunks)
    # 合并后所有数据行恰好出现一次
    all_rows = [ln for c in chunks for ln in c.content.splitlines()[2:]]
    assert all_rows == body
    # 覆盖 27-29 页且每块页码区间与行页码一致
    assert min(c.page for c in chunks) == 27
    assert max((c.page_end or c.page) for c in chunks) == 29
    assert any(c.page != (c.page_end or c.page) for c in chunks)


def test_decide_refusal_judge_rescue_and_block():
    low = _trace([RetrievedHit(chunk=_chunk("a", "闯红灯一次记6分"), score=0.7, rerank_score=0.32)], query="闯红灯扣几分")
    j1 = FakeJudges(default="supported")
    d1 = decide_refusal(low, judges=j1)
    assert d1.threshold_refused is True and d1.refused is False and d1.source == "judge_rescue"

    high = _trace([RetrievedHit(chunk=_chunk("b", "交强险保险期间为1年"), score=0.76, rerank_score=0.996)], query="交强险责任限额是多少")
    j2 = FakeJudges(default="unsupported")
    d2 = decide_refusal(high, judges=j2)
    assert d2.threshold_refused is False and d2.refused is True and d2.source == "judge_block"

    # unknown 或未启用判官 -> 回退阈值
    j3 = FakeJudges(default="unknown")
    assert decide_refusal(low, judges=j3).refused is True
    j4 = FakeJudges(default="supported", available=False)
    assert decide_refusal(low, judges=j4).refused is True and j4.calls == []


def test_evidence_judge_json_parsing_cache_and_failure():
    class FakeLLM:
        available = True

        def __init__(self):
            self.calls = 0

        def chat_messages(self, messages, temperature=0.0, max_tokens=None):
            self.calls += 1
            return '```json\n{"verdict":"unsupported","reason":"城市不符"}\n```'

    fake = FakeLLM()
    j = LLMJudges(llm=fake)
    hits = [RetrievedHit(chunk=_chunk("a", "内容"), rerank_score=0.5)]
    r1 = j.evidence("南京号牌费", hits)
    r2 = j.evidence("南京号牌费", hits)
    assert r1.verdict == "unsupported" and r1.reason == "城市不符"
    assert r1 is r2 and fake.calls == 1

    class ErrLLM:
        available = True

        def chat_messages(self, messages, temperature=0.0, max_tokens=None):
            raise TimeoutError("boom")

    j2 = LLMJudges(llm=ErrLLM())
    r = j2.evidence("别的问题", hits)
    assert r.verdict == "unknown" and r.error


def test_chat_api_judge_block_and_rescue(monkeypatch):
    class FakeRetr:
        def __init__(self, rr_score):
            self.rr_score = rr_score

        def counts(self):
            return {"vector": 10, "bm25": 10}

        def retrieve(self, query, config="C", top_k=5, city=None, use_rewrite=False):
            h = RetrievedHit(chunk=_chunk("c1", "闯红灯记6分"), score=0.7, rerank_score=self.rr_score)
            return _trace([h], query=query)

    monkeypatch.setattr(chat_api, "log_request", lambda payload: None)
    monkeypatch.setattr(
        chat_api, "LLMClient",
        lambda: type("L", (), {"available": True, "generate": lambda s, q, c: "记6分[1]", "stream": lambda s, q, c: iter(["记6分[1]"])})(),
    )
    client = TestClient(app)

    # 高重排分但判官判无依据 -> 拦截拒答
    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: FakeRetr(0.996))
    monkeypatch.setattr(chat_api, "_get_judges", lambda: FakeJudges(default="unsupported"))
    resp = client.post("/chat", json={"query": "文档外问题", "mode": "json"}).json()
    assert resp["refused"] is True and resp["judge_verdict"] == "unsupported"

    # 低重排分（阈值会拒）但判官判有据 -> 救回并生成答案
    monkeypatch.setattr(chat_api, "HybridRetriever", lambda: FakeRetr(0.32))
    monkeypatch.setattr(chat_api, "_get_judges", lambda: FakeJudges(default="supported"))
    resp2 = client.post("/chat", json={"query": "闯红灯扣几分", "mode": "json"}).json()
    assert resp2["refused"] is False and resp2["hit"] is True and resp2["answer"] == "记6分[1]"


def test_evaluator_with_fake_judges_and_llm(tmp_path, monkeypatch):
    from app.config import get_settings

    # 隔离 eval_dir，严禁 FakeJudges 的 0.5 测试分数写入真实 data/eval/faithfulness_details_*.json
    monkeypatch.setattr(get_settings(), "eval_dir", tmp_path)
    h_gold = RetrievedHit(chunk=_chunk("g1", "记分周期十二个月"), score=0.8, rerank_score=0.95)
    h_out = RetrievedHit(chunk=_chunk("out", "交强险保险期间1年"), score=0.8, rerank_score=0.99)

    class Retr:
        def retrieve(self, q, config="C", top_k=5, city=None):
            return _trace([h_out], query=q) if "火星" in q else _trace([h_gold], query=q)

    items = [
        {"id": "1", "question": "记分周期多长", "type": "single_hop", "gold_answer": "十二个月", "gold_chunk_ids": ["g1"], "should_refuse": False},
        {"id": "2", "question": "火星怎么办", "type": "refuse", "gold_answer": "", "gold_chunk_ids": [], "should_refuse": True},
    ]
    judges = FakeJudges(verdict_map={"记分周期多长": "supported", "火星怎么办": "unsupported"}, default="supported")
    llm = type("L", (), {"available": True, "generate": lambda self, q, c: "十二个月[1]"})()
    report = evaluate(Retr(), items, configs=["C"], judges=judges, llm=llm, run_faithfulness=True)
    m = report.metrics[0]
    assert m.refusal_accuracy == 1.0 and m.false_refusal_rate == 0.0
    assert m.faithfulness == 0.5 and m.generation_quality["refusal_judge_used"] is True
    assert (tmp_path / "faithfulness_details_C.json").exists()


def _load_script(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_judge_respects_switch_and_max_tokens():
    class RecLLM:
        available = True

        def __init__(self):
            self.kwargs = []

        def chat_messages(self, messages, temperature=0.0, max_tokens=None):
            self.kwargs.append(max_tokens)
            return '{"total_claims":2,"supported_claims":2,"relevance":5,"completeness":5}'

    from types import SimpleNamespace

    llm = RecLLM()
    st = SimpleNamespace(llm_judge_enabled=True, llm_faithfulness_enabled=False)
    j = LLMJudges(llm=llm, settings=st)
    assert j.faithfulness("q", "a", []).score is None and llm.kwargs == []
    st.llm_faithfulness_enabled = True
    v = j.faithfulness("q", "a", [])
    assert v.score == 1.0 and llm.kwargs == [512]


def test_eval_refusal_judge_stats_use_bool_not_object(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["eval_refusal_judge.py", "--config", "C"])
    mod = _load_script("eval_refusal_judge")
    settings = type("S", (), {"eval_dir": tmp_path})()
    monkeypatch.setattr(mod, "get_settings", lambda: settings)

    items = [
        {"id": "r1", "question": "Q_BLOCK", "type": "refuse", "should_refuse": True, "gold_chunk_ids": [], "gold_answer": ""},
        {"id": "a1", "question": "Q_RESCUE", "type": "single_hop", "should_refuse": False, "gold_chunk_ids": [], "gold_answer": ""},
        {"id": "r2", "question": "Q_KEEP", "type": "refuse", "should_refuse": True, "gold_chunk_ids": [], "gold_answer": ""},
        {"id": "a2", "question": "Q_PASS", "type": "single_hop", "should_refuse": False, "gold_chunk_ids": [], "gold_answer": ""},
    ]
    monkeypatch.setattr(mod, "load_eval_set", lambda: items)

    class Retr:
        def retrieve(self, q, config="C", top_k=5, city=None):
            rr = 0.5 if q == "Q_RESCUE" else 0.99  # Q_RESCUE 阈值拒，其余阈值放行
            h = RetrievedHit(chunk=_chunk("c1", "内容"), score=0.7, rerank_score=rr)
            t = _trace([h], query=q)
            t.config = config
            return t

    monkeypatch.setattr(mod, "HybridRetriever", lambda: Retr())

    verdicts = {"Q_BLOCK": "unsupported", "Q_RESCUE": "supported", "Q_KEEP": "unsupported", "Q_PASS": "supported"}

    class FakeJudgesWithLLM(FakeJudges):
        llm = type("L", (), {"ping": lambda self, timeout=60.0: (True, "OK")})()

        def evidence(self, query, hits):
            return JudgeVerdict(verdicts.get(query, "supported"), "ok")

    monkeypatch.setattr(mod, "LLMJudges", lambda: FakeJudgesWithLLM(available=True))
    assert mod.main() == 0
    import json

    out = json.loads((tmp_path / "refusal_judge_comparison.json").read_text(encoding="utf-8"))
    # 期望：r1(th False->judge True 对)，r2(th False->judge True 对)，拒答 2/2=1.0；
    # a1(th True->judge False 救回)，a2(th False 放行) -> 误拒 0/2=0.0
    tj = out["threshold_plus_judge"]
    assert tj["refusal_accuracy"] == 1.0 and tj["false_refusal_rate"] == 0.0
    assert tj["judge_blocks"] == 2 and tj["judge_rescues"] == 1
    # 验证不是对象真值：构造一个 judge 错判场景应能得到非 1 值
    verdicts["Q_PASS"] = "unsupported"  # a2 被误拦截
    assert mod.main() == 0
    out2 = json.loads((tmp_path / "refusal_judge_comparison.json").read_text(encoding="utf-8"))
    assert out2["threshold_plus_judge"]["false_refusal_rate"] == 0.5


def test_sample_faithfulness_preflight_blocks_offline_llm(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(sys, "argv", ["sample_faithfulness.py"])
    mod = _load_script("sample_faithfulness")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    settings = type("S", (), {"eval_dir": tmp_path / "eval", "llm_api_key": "ollama"})()
    monkeypatch.setattr(mod, "get_settings", lambda: settings)
    monkeypatch.setattr(
        mod,
        "LLMClient",
        lambda: type("L", (), {"available": True, "ping": lambda self, timeout=60.0: (False, "ConnectError: refused")})(),
    )
    assert mod.main() == 2
    assert not (tmp_path / "docs").exists() and not (tmp_path / "eval").exists()
