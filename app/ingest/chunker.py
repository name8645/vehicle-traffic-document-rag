"""结构感知切分（方案书 §三.1）：按标题层级聚合，表格独立成块。

- 单块 400–800 字，超长按句切；
- 块间留 10% 重叠；
- 表格块不切分，保留表头与列语义；
- OCR 块按页断开，保证页码溯源准确。
留痕：chunk 长度分布直方图（文本）。
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

from app.config import get_settings
from app.schemas import Chunk, ParsedBlock

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])")
ARTICLE_HEADING_RE = re.compile(r"^第[一二三四五六七八九十百零〇\d]+条")
ITEM_LINE_RE = re.compile(r"^[（(][一二三四五六七八九十\d]+[)）]")


def norm_article(line: str) -> str:
    return re.sub(r"[\s\u00a0]+", " ", line).strip()


def clean_article_title_path(title_path: list[str], article: str) -> list[str]:
    """移除被误当三级标题写入路径的（X）列表项，并把所属第X条修正为真实 governing article。"""
    if not article:
        return title_path
    cleaned = [t for t in title_path if not ITEM_LINE_RE.match(t.strip())]
    idx = next((i for i, t in enumerate(cleaned) if ARTICLE_HEADING_RE.match(t.strip())), None)
    if idx is not None:
        cleaned[idx] = article
    else:
        cleaned.append(article)
    return cleaned


@dataclass
class ChunkStats:
    total: int = 0
    text_chunks: int = 0
    table_chunks: int = 0
    ocr_chunks: int = 0
    length_histogram: dict[str, int] = field(default_factory=dict)
    median_chars: int = 0
    min_chars: int = 0
    max_chars: int = 0


def make_chunk_id(doc_id: str, page: int, seq: int, content: str) -> str:
    digest = hashlib.md5(content.encode("utf-8")).hexdigest()[:8]
    return f"{doc_id}__p{page}__{seq:03d}__{digest}"


def _split_long_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = [s for s in SENTENCE_SPLIT_RE.split(text) if s]
    if len(sentences) <= 1:
        return [text[i : i + max_chars] for i in range(0, len(text), max(1, max_chars - overlap))]
    pieces: list[str] = []
    buf = ""
    for s in sentences:
        if len(buf) + len(s) > max_chars and buf:
            pieces.append(buf)
            tail = buf[-overlap:] if overlap > 0 else ""
            buf = tail + s
        else:
            buf += s
    if buf:
        pieces.append(buf)
    return pieces


def standard_histogram(lengths: list[int], step: int = 100) -> dict[str, int]:
    buckets: Counter[str] = Counter()
    for n in lengths:
        lo = (n // step) * step
        buckets[f"{lo}-{lo + step - 1}"] += 1
    return dict(sorted(buckets.items(), key=lambda kv: int(kv[0].split("-")[0])))


class StructureAwareChunker:
    def __init__(
        self,
        min_chars: int | None = None,
        max_chars: int | None = None,
        overlap_ratio: float | None = None,
    ):
        s = get_settings()
        self.min_chars = min_chars or s.chunk_min_chars
        self.max_chars = max_chars or s.chunk_max_chars
        self.overlap_ratio = overlap_ratio if overlap_ratio is not None else s.chunk_overlap_ratio
        self.overlap = max(1, int(self.max_chars * self.overlap_ratio))

    def _to_chunk(
        self,
        block: ParsedBlock,
        seq: int,
        content: str,
        doc_type: str,
        page: int | None = None,
        page_end: int | None = None,
        title_path: list[str] | None = None,
    ) -> Chunk:
        p = block.page if page is None else page
        return Chunk(
            chunk_id=make_chunk_id(block.doc_id, p, seq, content),
            doc_id=block.doc_id,
            title=block.title,
            title_path=block.title_path if title_path is None else title_path,
            page=p,
            page_end=page_end if (page_end and page_end != p) else None,
            type=doc_type,  # type: ignore[arg-type]
            content=content,
            source_url=block.source_url,
            kind=block.kind,
            table_id=block.table_id,
        )

    def _table_pieces(self, block: ParsedBlock) -> list[tuple[str, int, int | None]]:
        """跨页/超长表格按行组切块，每块重复表名与表头，记录真实页码区间。"""
        lines = block.content.splitlines()
        prefix: list[str] = []
        idx = 0
        while idx < min(2, len(lines)) and lines[idx].startswith(("表名：", "表头：")):
            prefix.append(lines[idx])
            idx += 1
        body = lines[idx:]
        body_pages = (
            block.line_pages[idx : idx + len(body)]
            if len(block.line_pages) == len(lines)
            else [block.page] * len(body)
        )
        pieces: list[tuple[list[str], list[int]]] = []
        cur: list[str] = []
        cur_pages: list[int] = []
        prefix_chars = sum(len(p) for p in prefix)
        for ln, pg in zip(body, body_pages):
            is_note = ln.startswith("注") and " | " not in ln
            if cur and not is_note and prefix_chars + sum(len(x) for x in cur) + len(ln) > self.max_chars:
                pieces.append((cur, cur_pages))
                cur, cur_pages = [], []
            cur.append(ln)
            cur_pages.append(pg)
        if cur:
            pieces.append((cur, cur_pages))
        out: list[tuple[str, int, int | None]] = []
        for body_part, pg_part in pieces:
            pmin = min(pg_part) if pg_part else block.page
            pmax = max(pg_part) if pg_part else block.page
            text = "\n".join(prefix + body_part)
            out.append((text, pmin, pmax if pmax > pmin else None))
        return out

    def chunk(self, blocks: list[ParsedBlock], doc_type: str = "text") -> tuple[list[Chunk], ChunkStats]:
        chunks: list[Chunk] = []
        stats = ChunkStats()
        # group 元素：(block, seg_text, seg_article, seg_pages)；同组所有 segment 必须属于同一所属条
        group: list[tuple[ParsedBlock, str, str, list[int]]] = []
        group_chars = 0
        group_art = ""
        seq_by_group = 0
        active_article = ""  # 跨 block / 跨页跟踪最近的「第X条」标题

        def flush() -> None:
            nonlocal group, group_chars, seq_by_group
            if not group:
                return
            head, _, art, _ = group[0]
            body = "\n".join(g[1] for g in group)
            pieces = _split_long_text(body, self.max_chars, self.overlap)
            tpath = clean_article_title_path(head.title_path, art)
            body_lines = body.split("\n")
            flat_pages = [pg for g in group for pg in g[3]]
            seq_by_group += 1
            for idx, piece in enumerate(pieces, start=1):
                # 跨页/超长切分后分片若不含所属条标题（如块首是（八）闯红灯），显式补上条标题行
                text = piece if (not art or piece.lstrip().startswith(art.split(" ", 1)[0])) else f"{art}\n{piece}"
                used: set[int] = set()
                matched_pages: list[int] = []
                for pl in piece.split("\n"):
                    if not pl or pl == art:
                        continue
                    for li, bl in enumerate(body_lines):
                        if li not in used and bl == pl:
                            used.add(li)
                            matched_pages.append(flat_pages[li])
                            break
                pmin = min(matched_pages) if matched_pages else group[0][3][0]
                pmax = max(matched_pages) if matched_pages else group[-1][3][-1]
                chunks.append(
                    self._to_chunk(
                        head,
                        seq_by_group * 100 + idx,
                        text,
                        doc_type,
                        page=pmin,
                        page_end=pmax if pmax > pmin else None,
                        title_path=tpath,
                    )
                )
            group, group_chars = [], 0

        for block in blocks:
            # 表格独立成块，不与正文混；跨页合并表按行组切块并重复表头
            if block.kind == "table":
                flush()
                seq_by_group += 1
                for idx, (text, pmin, pend) in enumerate(self._table_pieces(block), start=1):
                    chunks.append(self._to_chunk(block, seq_by_group * 100 + idx, text, doc_type, page=pmin, page_end=pend))
                continue

            raw_lines = block.content.splitlines()
            line_pgs = (
                block.line_pages[: len(raw_lines)]
                if len(block.line_pages) == len(raw_lines) and raw_lines
                else [block.page] * len(raw_lines)
            )
            # 块内可能同时含上一页残余列表项与下一条标题，按「所属条」拆成连续段
            segments: list[tuple[str, list[str], list[int]]] = []
            for ln, pg in zip(raw_lines, line_pgs):
                s = ln.strip()
                if not s:
                    continue
                if ARTICLE_HEADING_RE.match(s):
                    active_article = norm_article(s)
                art_here = active_article
                if segments and segments[-1][0] == art_here:
                    segments[-1][1].append(ln)
                    segments[-1][2].append(pg)
                else:
                    segments.append((art_here, [ln], [pg]))

            chapter = block.title_path[0] if block.title_path else ""
            for art_here, seg_lines, seg_pgs in segments:
                seg_text = "\n".join(seg_lines)
                head_chapter = group[0][0].title_path[0] if group and group[0][0].title_path else ""
                group_art_cur = group[0][2] if group else ""
                # 跨所属条、跨章、跨页（OCR）、跨模块类型或超出上限时断开
                need_break = bool(group) and (
                    art_here != group_art_cur
                    or chapter != head_chapter
                    or group_chars + len(seg_text) > self.max_chars
                    or (block.kind == "ocr" and seg_pgs[0] != group[0][3][0])
                    or block.kind != group[0][0].kind
                )
                if need_break:
                    flush()
                group.append((block, seg_text, art_here, seg_pgs))
                group_chars += len(seg_text)
        flush()

        lengths = [c.char_count for c in chunks]
        stats.total = len(chunks)
        stats.ocr_chunks = sum(1 for c in chunks if c.kind == "ocr")
        stats.table_chunks = sum(1 for c in chunks if c.kind == "table")
        stats.text_chunks = stats.total - stats.table_chunks - stats.ocr_chunks
        stats.length_histogram = standard_histogram(lengths)
        if lengths:
            ordered = sorted(lengths)
            stats.min_chars = ordered[0]
            stats.max_chars = ordered[-1]
            stats.median_chars = ordered[len(ordered) // 2]
        return chunks, stats
