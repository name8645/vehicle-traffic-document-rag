"""GET /health 健康检查。"""
from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.errors import AppError
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


def safe_index_counts() -> dict[str, int]:
    counts = {"vector": 0, "bm25": 0}
    try:
        from app.retrieval.vector_store import VectorStore

        counts["vector"] = VectorStore().count()
    except Exception:
        pass
    try:
        from app.retrieval.bm25_index import BM25Index

        counts["bm25"] = BM25Index().count()
    except Exception:
        pass
    return counts


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    s = get_settings()
    counts = safe_index_counts()
    warnings: list[str] = []
    if counts.get("vector", 0) == 0 or counts.get("bm25", 0) == 0:
        warnings.append("索引为空或未完整建索引，请先执行入库")
        status = "degraded"
    elif counts.get("vector") != counts.get("bm25"):
        warnings.append(f"向量索引与 BM25 索引块数不一致：{counts}")
        status = "degraded"
    else:
        status = "ok"
    if not s.llm_api_key:
        warnings.append("LLM_API_KEY 未配置，/chat 将返回检索片段降级答案")
    return HealthResponse(
        status=status,
        index_counts=counts,
        warnings=warnings,
        config={
            "embedding_model": s.embedding_model,
            "rerank_model": s.rerank_model,
            "refuse_score_threshold": s.refuse_score_threshold,
            "refuse_rerank_threshold": s.refuse_rerank_threshold,
            "llm_configured": bool(s.llm_api_key),
            "llm_provider": s.llm_provider or "local",
            "llm_base_url": s.llm_base_url,
            "llm_model": s.llm_model,
        },
    )
