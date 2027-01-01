"""前端页面聚合接口：索引规模、当前模型服务状态与文档清单。"""
from __future__ import annotations

from fastapi import APIRouter

from app.api.health import safe_index_counts
from app.api.llm import probe_active
from app.config import get_settings
from app.ingest.base import load_manifest
from app.llm_config import get_state
from app.retrieval.query_rewrite import CONFIG_D_DEPRECATED, CONFIG_D_NOTE

router = APIRouter(tags=["ui"])


@router.get("/api/overview")
def overview(refresh: int = 0) -> dict:
    s = get_settings()
    docs: list[dict] = []
    try:
        for d in load_manifest():
            docs.append(
                {
                    "doc_id": d.doc_id,
                    "title": d.title,
                    "type": d.type,
                    "pages": d.pages,
                    "purpose": d.purpose,
                    "source_org": d.source_org,
                    "source_url": d.source_url,
                }
            )
    except Exception:
        docs = []
    counts = safe_index_counts()
    connection = probe_active(s, refresh=bool(refresh))
    state = get_state(s)
    state["connection"] = connection
    type_counts: dict[str, int] = {}
    for d in docs:
        type_counts[d["type"]] = type_counts.get(d["type"], 0) + 1
    return {
        "index_counts": counts,
        "index_ready": counts.get("vector", 0) > 0
        and counts.get("vector", 0) == counts.get("bm25", 0),
        "llm_reachable": bool(connection.get("ok")),
        "llm_provider": s.llm_provider or "local",
        "llm_model": s.llm_model,
        "llm_base_url": s.llm_base_url,
        "llm": state,
        "documents": docs,
        "doc_type_counts": type_counts,
        "config_notes": {"D": CONFIG_D_NOTE} if CONFIG_D_DEPRECATED else {},
    }
