"""检索链路单元测试：RRF / BM25 / 改写 / 城市过滤 / 拒答口径。"""
from __future__ import annotations

from app.generation.refusal import refusal_signal, retrieval_confidence, should_refuse
from app.retrieval.bm25_index import BM25Index
from app.retrieval.hybrid import _prefer_city
from app.retrieval.query_rewrite import normalize_colloquial, rewrite_query
from app.retrieval.rrf import rrf_fuse
from app.schemas import Chunk, RetrievalTrace, RetrievedHit


def _chunk(cid: str, content: str, title: str = "文档", doc_type: str = "text") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="d",
        title=title,
        title_path=[title],
        page=1,
        type=doc_type,  # type: ignore[arg-type]
        content=content,
    )


def test_rrf_fuse_prefers_both_lists_and_keeps_ranks():
    a = RetrievedHit(chunk=_chunk("a", "甲"), score=0.9, vector_rank=1)
    b = RetrievedHit(chunk=_chunk("b", "乙"), score=0.8, vector_rank=2)
    c = RetrievedHit(chunk=_chunk("c", "丙"), score=0.7, vector_rank=3)
    bm = RetrievedHit(chunk=_chunk("c", "丙"), score=12.0, bm25_rank=1)
    bm2 = RetrievedHit(chunk=_chunk("a", "甲"), score=9.0, bm25_rank=2)
    fused = rrf_fuse([[a, b, c], [bm, bm2]], k=60)
    ids = [h.chunk.chunk_id for h in fused]
    # a 两路都在前二，应排第一；c 一路第 3 一路第 1 排第二
    assert ids[0] == "a" and ids[1] == "c"
    assert fused[0].vector_rank == 1 and fused[0].bm25_rank == 2
    assert fused[1].vector_rank == 3 and fused[1].bm25_rank == 1
    assert [h.fused_rank for h in fused] == [1, 2, 3]


def test_bm25_index_build_and_search(tmp_path):
    idx = BM25Index(index_path=tmp_path / "bm25.pkl")
    chunks = [
        _chunk("c1", "机动车驾驶证记分周期为十二个月，满分为12分。"),
        _chunk("c2", "电动自行车登记上牌需要提供身份证明。"),
        _chunk("c3", "机动车号牌工本费收费标准为100元。"),
    ]
    idx.build(chunks)
    hits = idx.search("记分周期 满分", top_k=3)
    assert hits and hits[0].chunk.chunk_id == "c1"
    assert hits[0].bm25_rank == 1


def test_rewrite_query_expands_aliases():
    q = rewrite_query("道交法里162号令的记分周期怎么算")
    assert "道路交通安全法" in q and "机动车驾驶证申领和使用规定" in q
    assert rewrite_query("机动车号牌多少钱") == "机动车号牌多少钱"


def test_normalize_colloquial_expands_v2_phrases_without_written_noise():
    cases = {
        "不戴头盔罚多少钱": "驾驶摩托车不戴安全头盔 罚款 处罚",
        "换驾驶证要啥材料": "机动车驾驶证期满换证 申请材料 提交的证明 凭证",
        "车卖掉过户要什么材料": "机动车转移登记 转让登记 申请材料",
        "撞了车没人受伤要不要报警": "未造成人身伤亡 仅造成轻微财产损失",
        "校车要拿到啥许可才能接学生": "校车使用许可 校车标牌 申请",
    }
    for q, expect in cases.items():
        out = normalize_colloquial(q)
        assert out.startswith(q)  # 原查询词不丢
        assert expect in out
    # 书面查询不触发口语扩展，避免稀释向量/BM25
    written = "机动车驾驶证有效期分为哪几种"
    assert normalize_colloquial(written) == written


def test_prefer_city_puts_city_first_and_falls_back():
    hits = [
        RetrievedHit(chunk=_chunk("nn", "汽车反光号牌 100元", title="南宁市公安局交通警察支队行政事业性收费公示")),
        RetrievedHit(chunk=_chunk("sx", "汽车号牌反光100元/副", title="绍兴市公安局交管支队车辆管理所事业性收费目录清单")),
    ]
    ordered = _prefer_city(hits, "绍兴")
    assert ordered[0].chunk.chunk_id == "sx"
    # 无匹配时保持原序
    assert [h.chunk.chunk_id for h in _prefer_city(hits, "乌鲁木齐")] == ["nn", "sx"]


def test_refusal_signal_prefers_rerank_and_falls_back_to_vector():
    hit = RetrievedHit(chunk=_chunk("a", "内容"), score=0.05, rerank_score=-3.2)
    trace = RetrievalTrace(
        config="C",
        query="q",
        vector_hits=[RetrievedHit(chunk=_chunk("a", "内容"), score=0.72)],
        final_hits=[hit],
    )
    # 观测值仍是向量余弦；拒答判据在 C/D 下取 top1 重排分
    assert retrieval_confidence(trace) == 0.72
    assert refusal_signal(trace) == (-3.2, "rerank")
    assert should_refuse(trace.final_hits, confidence=-3.2, signal="rerank") is True
    assert should_refuse(trace.final_hits, confidence=6.0, signal="rerank") is False
    # A/B 无重排分：退回向量余弦阈值
    vec_only = RetrievedHit(chunk=_chunk("a", "内容"), score=0.72)
    trace_b = RetrievalTrace(config="B", query="q", vector_hits=[vec_only], final_hits=[vec_only])
    assert refusal_signal(trace_b) == (0.72, "vector")
    assert should_refuse(trace_b.final_hits, confidence=0.72) is False
    assert should_refuse(trace_b.final_hits, confidence=0.20) is True
    assert should_refuse([], confidence=0.9) is True
    assert should_refuse(trace_b.final_hits, confidence=0.72, llm_says_no_evidence=True) is True
