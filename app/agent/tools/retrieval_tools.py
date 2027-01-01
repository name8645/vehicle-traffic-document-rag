"""只读检索工具：hybrid_retrieve / compare_articles / get_article_context。"""
from __future__ import annotations

import re
from typing import Any

from app.evidence.store import new_evidence_id, put_evidence
from app.evidence.models import EvidenceItem
from app.retrieval.hybrid import HybridRetriever
from app.schemas import Citation, RetrievedHit

_ARTICLE_RE = re.compile(r"(?:第)\s*([一二三四五六七八九十百零0-9]+)\s*(?:条|号令)")


def _evidence_for_hits(hits: list[RetrievedHit], trace_id: str) -> list[str]:
    ids: list[str] = []
    for h in hits[:20]:
        c = h.chunk
        eid = new_evidence_id()
        put_evidence(EvidenceItem(
            evidence_id=eid, source_type="kb_pdf", trace_id=trace_id, doc_id=c.doc_id,
            page=c.page, text=c.content, quote_span=c.content[:300], model_name="hybrid_retriever",
        ))
        ids.append(eid)
    return ids


def hybrid_retrieve(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    ret = HybridRetriever()
    trace = ret.retrieve(
        args["query"],
        config=args.get("config", "C"),
        top_k=int(args.get("top_k", 5)),
        city=args.get("city"),
        use_rewrite=bool(args.get("use_rewrite", False)),
    )
    hits = trace.final_hits
    evidence_ids = _evidence_for_hits(hits, str(ctx.get("trace_id") or ctx.get("run_id") or ""))
    return {
        "query": args["query"],
        "hits": [
            {"chunk_id": h.chunk.chunk_id, "doc_id": h.chunk.doc_id, "title": h.chunk.title,
             "page": h.chunk.page, "content": h.chunk.content, "evidence_id": eid}
            for h, eid in zip(hits, evidence_ids)
        ],
        "evidence_ids": evidence_ids,
        "top1_score": round(float(hits[0].rerank_score or hits[0].score), 4) if hits else 0.0,
    }


def compare_articles(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """双侧独立检索并各自保留锚定证据，避免跨查询 rerank 分混排。"""
    left = hybrid_retrieve({"query": args["query_a"], "city": args.get("city"), "top_k": int(args.get("top_k", 4))}, ctx)
    right = hybrid_retrieve({"query": args["query_b"], "city": args.get("city"), "top_k": int(args.get("top_k", 4))}, ctx)
    return {
        "a": left["hits"], "b": right["hits"],
        "evidence_ids": left["evidence_ids"] + right["evidence_ids"],
    }


def get_article_context(args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    """法条树精确取条：按 law_name + article_no 过滤完整款项（含但书/除外条款）。"""
    from app.retrieval.vector_store import VectorStore

    store = VectorStore()
    chunks = store.all_chunks() if hasattr(store, "all_chunks") else []
    law = str(args.get("law_name") or "").strip()
    article = str(args.get("article_no") or "").strip()
    needle = _ARTICLE_RE.search(article)
    key = needle.group(1) if needle else article
    matched = [
        c for c in chunks
        if (not law or law in (c.title or "")) and (not key or f"第{key}条" in c.content or article in c.title)
    ]
    matched = matched[:12]
    trace_id = str(ctx.get("trace_id") or ctx.get("run_id") or "")
    ids = []
    for c in matched:
        eid = new_evidence_id()
        put_evidence(EvidenceItem(
            evidence_id=eid, source_type="kb_pdf", trace_id=trace_id, doc_id=c.doc_id,
            page=c.page, text=c.content, quote_span=c.content[:300], model_name="article_tree",
        ))
        ids.append(eid)
    return {
        "law_name": law, "article_no": article, "count": len(matched),
        "articles": [{"chunk_id": c.chunk_id, "title": c.title, "page": c.page, "content": c.content,
                      "evidence_id": eid} for c, eid in zip(matched, ids)],
        "evidence_ids": ids,
    }
