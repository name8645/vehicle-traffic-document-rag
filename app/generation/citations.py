"""上下文拼装与引用格式化（方案书 §三 在线问答线）。"""
from __future__ import annotations

from app.schemas import Citation, RetrievedHit

EXCERPT_CHARS = 240


def page_label(page: int, page_end: int | None = None) -> str:
    if page_end and page_end != page:
        return f"第{page}-{page_end}页"
    return f"第{page}页"


def build_context(hits: list[RetrievedHit]) -> tuple[str, list[Citation]]:
    """按命中顺序编号，拼装带引用编号的上下文。"""
    lines: list[str] = []
    citations: list[Citation] = []
    for idx, hit in enumerate(hits, start=1):
        c = hit.chunk
        lines.append(
            f"[{idx}] 《{c.title}》 {page_label(c.page, c.page_end)} / {c.doc_id}"
            + (f" / 表格 {c.table_id}" if c.table_id else "")
            + f"\n标题路径：{' > '.join(c.title_path)}\n"
            f"内容：{c.content}"
        )
        citations.append(
            Citation(
                index=idx,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                title=c.title,
                page=c.page,
                page_end=c.page_end,
                source_url=c.source_url,
                excerpt=c.content[:EXCERPT_CHARS],
                kind=c.kind,
                table_id=c.table_id,
            )
        )
    return "\n\n".join(lines), citations


def format_citations(citations: list[Citation]) -> str:
    return "\n".join(
        f"[{c.index}] {c.title}（{page_label(c.page, c.page_end)}） {c.source_url}" for c in citations
    )
