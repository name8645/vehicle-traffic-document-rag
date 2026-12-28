"""RRF 融合：不同量纲分数不直接相加（方案书 §三.3）。

保留两路排序明细，供评测与坏例分析。
"""
from __future__ import annotations

from collections import defaultdict

from app.config import get_settings
from app.schemas import RetrievedHit


def rrf_fuse(
    rankings: list[list[RetrievedHit]],
    k: int | None = None,
    weights: list[float] | None = None,
) -> list[RetrievedHit]:
    """输入多路有序检索结果，输出按 RRF 分降序的融合列表。"""
    k = k if k is not None else get_settings().rrf_k
    weights = weights or [1.0] * len(rankings)
    by_id: dict[str, RetrievedHit] = {}
    scores: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int | None]] = defaultdict(
        lambda: {"vector_rank": None, "bm25_rank": None}
    )

    for idx, ranked in enumerate(rankings):
        key = "vector_rank" if idx == 0 else ("bm25_rank" if idx == 1 else f"rank_{idx}")
        for rank, hit in enumerate(ranked, start=1):
            cid = hit.chunk.chunk_id
            if cid not in by_id:
                by_id[cid] = hit.model_copy(deep=True)
            scores[cid] += weights[idx] / (k + rank)
            ranks[cid][key] = rank

    fused: list[RetrievedHit] = []
    for cid, score in sorted(scores.items(), key=lambda x: -x[1]):
        hit = by_id[cid]
        hit.score = round(score, 6)
        hit.vector_rank = ranks[cid]["vector_rank"]
        hit.bm25_rank = ranks[cid]["bm25_rank"]
        hit.fused_rank = len(fused) + 1
        fused.append(hit)
    return fused
