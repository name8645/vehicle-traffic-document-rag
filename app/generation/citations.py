"""上下文拼装与引用格式化（方案书 §三 在线问答线）。

引用卡片同时保留两个字段：
- ``excerpt``：兼容旧契约的开头 240 字摘录；
- ``matched_quote``：按查询词/答案句与命中块做句级相似度定位出的支撑句窗口（≤300 字），
  解决「支撑依据落在 chunk 后半段、卡片只显示开头 240 字」的问题。
"""
from __future__ import annotations

import re

from app.schemas import Citation, RetrievedHit

EXCERPT_CHARS = 240
MATCHED_QUOTE_MAX_CHARS = 300

_SENTENCE_SPLIT = re.compile(r"(?<=[。；！？!?.;])|\n+")
_TERM_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_STOPWORDS = {"的", "了", "和", "是", "在", "与", "及", "对", "为", "有", "什么", "哪些", "如何", "怎么", "吗", "呢", "the", "and", "for"}


def page_label(page: int, page_end: int | None = None) -> str:
    if page_end and page_end != page:
        return f"第{page}-{page_end}页"
    return f"第{page}页"


def _terms(text: str) -> set[str]:
    """抽取中文二元组 + 英文/数字词，作为句级相似度的轻量词项。"""
    out: set[str] = set()
    for part in _TERM_RE.findall((text or "").lower()):
        if re.fullmatch(r"[a-z0-9]+", part):
            if len(part) >= 2 and part not in _STOPWORDS:
                out.add(part)
            continue
        if len(part) == 1:
            if part not in _STOPWORDS:
                out.add(part)
        else:
            for i in range(len(part) - 1):
                bigram = part[i : i + 2]
                if bigram not in _STOPWORDS:
                    out.add(bigram)
    return out


def _sentence_spans(content: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for piece in _SENTENCE_SPLIT.split(content or ""):
        if not piece:
            continue
        start = (content or "").find(piece, pos)
        if start < 0:
            start = pos
        end = min(start + len(piece), len(content or ""))
        if piece.strip():
            spans.append((start, end, piece))
        pos = end
    return spans


def select_matched_quote(
    content: str,
    query: str = "",
    answer: str = "",
    max_chars: int = MATCHED_QUOTE_MAX_CHARS,
) -> str:
    """定位最能支撑 query/answer 的句级窗口，保证窗口包含锚点句且不超过 max_chars。"""
    text = (content or "").strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    spans = _sentence_spans(text)
    if not spans:
        return text[:max_chars]

    q_terms = _terms(query)
    a_terms = _terms(answer)
    anchor_idx = 0
    best_score = -1.0
    for idx, (_, _, sentence) in enumerate(spans):
        terms = _terms(sentence)
        if not terms:
            continue
        score = len(terms & q_terms) * 1.0 + len(terms & a_terms) * 0.6
        if score > best_score:
            best_score = score
            anchor_idx = idx

    _, _, anchor = spans[anchor_idx]
    if len(anchor) > max_chars:
        # 单句超长：以锚点句内命中词最密集处为中心截取，避免只取句首漏掉关键条件
        low = anchor.lower()
        q_hits = [low.find(t) for t in sorted(q_terms, key=len, reverse=True) if low.find(t) >= 0]
        focus = min(q_hits) if q_hits else 0
        start = max(0, min(focus - max_chars // 3, len(anchor) - max_chars))
        return anchor[start : start + max_chars].strip()

    # 从锚点句向前后扩展相邻句，优先靠近锚点且词项重合度高的句，最后按原文顺序拼装
    chosen = [anchor_idx]
    used = len(anchor)
    candidates = [i for i in range(len(spans)) if i != anchor_idx]
    candidates.sort(key=lambda i: (abs(i - anchor_idx), -len(_terms(spans[i][2]) & (q_terms | a_terms))))
    for idx in candidates:
        sentence = spans[idx][2]
        if used + len(sentence) + 1 > max_chars:
            continue
        chosen.append(idx)
        used += len(sentence) + 1
    chosen.sort()
    window = "".join(spans[i][2] for i in chosen)
    if len(window) <= max_chars and window.strip():
        return window.strip()
    return text[:max_chars].strip()


def build_context(hits: list[RetrievedHit], query: str = "") -> tuple[str, list[Citation]]:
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
                matched_quote=select_matched_quote(c.content, query=query),
                kind=c.kind,
                table_id=c.table_id,
                bbox=getattr(c, "bbox", None),
                evidence_id=getattr(c, "evidence_id", ""),
            )
        )
    return "\n\n".join(lines), citations


def refine_matched_quotes(
    citations: list[Citation],
    hits: list[RetrievedHit],
    query: str = "",
    answer: str = "",
) -> list[Citation]:
    """答案生成后用答案句二次定位支撑句窗口（不改变编号、摘录和其他字段）。"""
    if not citations or not answer:
        return citations
    by_key = {(h.chunk.doc_id, h.chunk.chunk_id): h.chunk.content for h in hits}
    out: list[Citation] = []
    for c in citations:
        content = by_key.get((c.doc_id, c.chunk_id))
        if content is None:
            out.append(c)
            continue
        quote = select_matched_quote(content, query=query, answer=answer)
        out.append(c.model_copy(update={"matched_quote": quote}))
    return out


def separate_refusal_citations(citations: list[Citation], refused: bool) -> tuple[list[Citation], list[Citation]]:
    """拒答时不把检索候选混排成「参考来源」，仅保留在 nearby_unadopted_hits 供审计。"""
    if not refused:
        return citations, []
    return [], list(citations)


def format_citations(citations: list[Citation]) -> str:
    return "\n".join(
        f"[{c.index}] {c.title}（{page_label(c.page, c.page_end)}） {c.source_url}" for c in citations
    )
