"""混合检索总控：A 纯向量 / B 向量+BM25(RRF) / C B+重排 / D C+query 改写。"""
from __future__ import annotations

import logging

from app.config import get_settings
from app.retrieval.bm25_index import BM25Index
from app.retrieval.query_rewrite import CONFIG_D_NOTE, normalize_colloquial, rewrite_query

logger = logging.getLogger("vehicle_rag.retrieval")
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.rrf import rrf_fuse
from app.retrieval.vector_store import VectorStore
from app.schemas import RetrievalTrace, RetrievedHit


def _prefer_city(hits: list[RetrievedHit], city: str | None) -> list[RetrievedHit]:
    """地方标准问题按城市软过滤：命中城市则前置，无命中则保持原序。"""
    if not city:
        return hits
    matched, others = [], []
    for h in hits:
        c = h.chunk
        hay = " ".join([c.title, " ".join(c.title_path), c.content[:800]])
        (matched if city in hay else others).append(h)
    return matched + others if matched else hits


class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore | None = None,
        bm25_index: BM25Index | None = None,
        reranker: CrossEncoderReranker | None = None,
    ):
        self.vector_store = vector_store or VectorStore()
        self.bm25_index = bm25_index or BM25Index()
        self.reranker = reranker or CrossEncoderReranker()

    def retrieve(
        self,
        query: str,
        config: str = "C",
        top_k: int | None = None,
        city: str | None = None,
        use_rewrite: bool = False,
    ) -> RetrievalTrace:
        s = get_settings()
        top_k = top_k or s.rerank_top_k
        if config not in {"A", "B", "C", "D"}:
            raise ValueError(f"未知检索配置：{config}")

        q = query
        rewrite_used = False
        if config == "D" or use_rewrite:
            logger.warning("使用已弃用的规则改写（配置 D / use_rewrite）：%s", CONFIG_D_NOTE)
            q = rewrite_query(query)
            rewrite_used = q != query
        if getattr(s, "colloquial_expand_enabled", True):
            q = normalize_colloquial(q)

        vec_hits = self.vector_store.search(q, top_k=s.vector_top_k)
        trace = RetrievalTrace(
            config=config,
            query=query,
            vector_hits=vec_hits,
            rewrite_used=rewrite_used,
            rewritten_query=q if rewrite_used else "",
        )

        if config == "A":
            ordered = _prefer_city(vec_hits, city)
            trace.final_hits = ordered[:top_k]
            trace.fused_hits = ordered
            return trace

        bm25_hits = self.bm25_index.search(q, top_k=s.bm25_top_k)
        trace.bm25_hits = bm25_hits
        fused = rrf_fuse([vec_hits, bm25_hits])
        fused = _prefer_city(fused, city)
        trace.fused_hits = fused[: max(top_k, 20)]  # 保留 Recall@20 评测所需

        if config == "B":
            trace.final_hits = fused[:top_k]
            return trace

        trace.final_hits = self.reranker.rerank(q, fused[:20], top_k=top_k)
        return trace

    def counts(self) -> dict[str, int]:
        return {
            "vector": self.vector_store.count(),
            "bm25": self.bm25_index.count(),
        }
