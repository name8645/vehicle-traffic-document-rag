"""PDF 矢量表格识别与跨页合并（GB 17761 等无文本表格结构的国标版式）。

- 用 PyMuPDF `page.find_tables()` 按表格框线定位表格区域与单元格，避免正文行流把表格揉碎；
- 把 PDF 内部因字距导致的断字（`51\\n.` -> `5.1`、`641b)\\n..` -> `6.4.1b)`）还原；
- 同表号、同表头且相邻页（含 `(续)` 标记或跨页位置特征）的表格合并为一个逻辑表块：
  - 续页重复表头只保留一次；
  - 块记录起始页 `page` 与结束页 `page_end`，每行真实页码存 `line_pages`；
  - 超长的合并表在切分阶段按行组拆块，每块重复「表名 + 表头」，保证 512 token 内可嵌入且行组不脱离表头。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf

from app.schemas import DocumentMeta, ParsedBlock

TABLE_NO_RE = re.compile(r"表\s*([A-Z]\s*\d+(?:\.\d+)?|\d+(?:\.\d+)?)")
CAPTION_START_RE = re.compile(r"^表\s*[A-Z]?\s*\d+")
CONT_MARK_RE = re.compile(r"[（(]\s*续\s*[)）]")
CLAUSE_NO_RE = re.compile(r"^\d+(\.\d+)+[a-z]?\)?$")

HDR_KW_RE = re.compile(r"检验项目|章条号|试验条件|项目|参数|单位|例行|确认")

# PDF 单元格内字序错位修正表（PyMuPDF 跨行文本抽取顺序问题）
FIX_MAP = {
    "生产致性检验一": "生产一致性检验",
    "生产致性检验": "生产一致性检验",
}


@dataclass
class PdfTableFragment:
    page: int
    page_height: float
    bbox: tuple[float, float, float, float]
    caption: str
    table_no: str
    header_labels: list[str]
    rows: list[list[str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    is_continuation: bool = False


def norm_cell(raw: str | None) -> str:
    """规范化单元格文本，还原被换行拆开的条款号（如 `51\\n.` -> `5.1`）。"""
    if raw is None:
        return ""
    s = str(raw).replace("\u3000", " ").strip()
    if not s:
        return ""
    m = re.fullmatch(r"\s*(\d+)\s*([a-z]\)?)?\s*\n\s*(\.+)\s*([a-z]\)?)?\s*", s)
    if m and len(m.group(1)) == len(m.group(3)) + 1:
        suffix = (m.group(2) or "") + (m.group(4) or "")
        s = ".".join(m.group(1)) + suffix
    elif m and len(m.group(3)) == 1 and len(m.group(1)) == 3:
        # 如 "610\n." -> 6.10（两位小版本号被压成一行数字）
        s = f"{m.group(1)[0]}.{m.group(1)[1:]}"
    s = re.sub(r"\s+", "", s)
    s = s.replace("反射器照、明和鸣号装置", "反射器、照明和鸣号装置")
    for k, v in FIX_MAP.items():
        s = s.replace(k, v)
    return s


def _is_header_row(cells: list[str]) -> bool:
    joined = "".join(cells)
    if not joined:
        return False
    # 含具体章条号的是数据行，不是表头
    if re.search(r"\d+\.\d+", joined):
        return False
    return bool(HDR_KW_RE.search(joined))


def _header_labels(hrows: list[list[str]]) -> list[str]:
    n = len(hrows[0])
    labels: list[str] = []
    last_base = ""
    for j in range(n):
        base = hrows[0][j] if hrows[0][j] else last_base
        if hrows[0][j]:
            last_base = base
        sub = hrows[1][j] if len(hrows) > 1 and j < len(hrows[1]) else ""
        label = f"{base}-{sub}" if base and sub and base != sub else (base or sub)
        labels.append(label)
    # 相邻同名列（合并表头拆列）时，首列标为分类列便于区分
    for i in range(len(labels) - 1):
        if labels[i] and labels[i] == labels[i + 1]:
            labels[i] = f"{labels[i]}(分类)"
    return labels


def _convert_raw_table(raw_rows: list[list]) -> tuple[list[str], list[list[str]], list[str]]:
    """返回 (表头标签, 规范化数据行)。跨列合并导致的可变层级列用「非空项路径 / 连接」归一。"""
    notes: list[str] = []
    kept_raw: list[list] = []
    for r in raw_rows:
        raw_non_empty = [str(c).strip() for c in r if c is not None and str(c).strip()]
        if raw_non_empty and raw_non_empty[0].startswith("注"):
            notes.append(re.sub(r"\s+", " ", " ".join(raw_non_empty)))
        else:
            kept_raw.append(r)
    cleaned = [[norm_cell(c) for c in r] for r in kept_raw if any(norm_cell(c) for c in r)]
    if len(cleaned) < 2:
        return [], [], notes
    hcount = 0
    while hcount < min(3, len(cleaned) - 1) and _is_header_row(cleaned[hcount]):
        hcount += 1
    if hcount == 0:
        hcount = 1
    hrows = cleaned[:hcount]
    drows = cleaned[hcount:]
    ncols = max(len(r) for r in cleaned)

    # 章条号-检验矩阵表（表2 类）：尾部 5 列固定为「要求章条号、试验方法章条号、型式、例行、确认」，
    # 前面 1~3 列为可变层级的检验项目名称，按非空顺序拼接，不臆造被合并掉的父级标签。
    h0 = hrows[0] + [""] * (ncols - len(hrows[0]))
    h1 = (hrows[1] if len(hrows) > 1 else []) + [""] * (ncols - len(hrows[1] if len(hrows) > 1 else []))
    if "章条号" in "".join(h0) and len(drows[0]) >= 6:
        labels = ["检验项目", "要求章条号", "试验方法章条号", "型式试验", "例行检验", "确认检验"]
        out_rows: list[list[str]] = []
        for r in drows:
            r = r + [""] * (ncols - len(r))
            tail = r[-5:]
            lead = [c for c in r[:-5] if c]
            if not lead and not any(tail):
                continue
            out_rows.append([" / ".join(lead)] + tail)
        return labels, out_rows, notes

    # 普通表（表1 等）：按列对齐，竖向合并的 None 单元格用上一行值填充
    keep = [
        j for j in range(ncols)
        if any(j < len(r) and r[j] for r in drows) or h0[j]
    ]
    if len(keep) < 2:
        return [], [], notes
    hrows_k = [[(h[j] if j < len(h) else "") for j in keep] for h in hrows[:2]]
    labels = _header_labels(hrows_k)
    out_rows = []
    prev = [""] * len(keep)
    for r in drows:
        cur = [r[j] if j < len(r) else "" for j in keep]
        filled = [cur[k] or prev[k] for k in range(len(keep))]
        prev = filled
        if any(filled):
            out_rows.append(filled)
    return labels, out_rows, notes


def _find_caption_above(text_blocks: list[tuple], bbox) -> tuple[str, tuple | None]:
    """在表格上方 70pt 内找最近的表题行（不以句号结尾的短行或 表X 开头行）。"""
    y0 = bbox[1]
    candidates = []
    for b in text_blocks:
        bx0, by0, bx1, by1, text = b[0], b[1], b[2], b[3], b[4]
        txt = re.sub(r"\s+", " ", text).strip()
        txt = re.sub(r"^表\s+(\d)", r"表\1", txt)
        if not txt:
            continue
        if by1 <= y0 + 3 and by0 >= y0 - 70:
            compact = txt.replace(" ", "")
            if CAPTION_START_RE.match(compact):
                candidates.append((y0 - by1, compact, (bx0, by0, bx1, by1)))
            elif len(compact) <= 60 and not compact.endswith("。") and not candidates:
                candidates.append((y0 - by1 + 5, compact, (bx0, by0, bx1, by1)))
    if not candidates:
        return "", None
    candidates.sort(key=lambda x: x[0])
    _, cap, cb = candidates[0]
    return cap, cb


def extract_pdf_tables_and_prose(
    pdf: pymupdf.Document, doc: DocumentMeta
) -> tuple[list[str], list[int], list[ParsedBlock]]:
    """按页抽取非表格正文行与合并后的跨页表格块。"""
    prose_lines: list[str] = []
    prose_pages: list[int] = []
    fragments: list[PdfTableFragment] = []
    # 记录每页需从正文排除的 bbox（表格框 + 表题行）
    page_exclusions: dict[int, list[tuple]] = {}
    # 先记录每页所有表格片段与排除框，再按文档顺序扫描正文行
    frags_by_page: dict[int, list[PdfTableFragment]] = {}

    for pno, page in enumerate(pdf, start=1):
        tbs = page.get_text("blocks")
        found_tables = []
        try:
            for t in page.find_tables().tables:
                if t.col_count < 2 or t.row_count < 3:
                    continue
                found_tables.append(t)
        except Exception:
            found_tables = []

        excl: list[tuple] = []
        page_frags: list[PdfTableFragment] = []
        for t in found_tables:
            cap, cap_box = _find_caption_above(tbs, t.bbox)
            labels, rows, notes = _convert_raw_table(t.extract())
            if not rows or len(labels) < 2:
                continue
            m = TABLE_NO_RE.search(cap.replace(" ", "")) if cap else None
            tno = m.group(1).replace(" ", "") if m else ""
            frag = PdfTableFragment(
                page=pno,
                page_height=float(page.rect.height),
                bbox=tuple(t.bbox),
                caption=CONT_MARK_RE.sub("", cap).strip(),
                table_no=tno,
                header_labels=labels,
                rows=rows,
                notes=notes,
                is_continuation=bool(CONT_MARK_RE.search(cap)),
            )
            page_frags.append(frag)
            excl.append(t.bbox)
            if cap_box is not None and CAPTION_START_RE.match(cap.replace(" ", "")):
                excl.append(cap_box)
        frags_by_page[pno] = page_frags
        page_exclusions[pno] = excl

    # 跨页合并：同表号、同表头、相邻页，且满足「续表标记」或「上页表到底部且本页表在顶部」
    logical: list[list[PdfTableFragment]] = []
    for pno in sorted(frags_by_page):
        for f in frags_by_page[pno]:
            if logical and f.table_no:
                prev_group = logical[-1]
                prev = prev_group[-1]
                if (
                    prev.table_no == f.table_no
                    and prev.header_labels == f.header_labels
                    and f.page - prev.page == 1
                    and (f.is_continuation or (prev.bbox[3] >= prev.page_height * 0.75 and f.bbox[1] <= 180))
                ):
                    prev_group.append(f)
                    continue
            logical.append([f])

    # 每页正文行（排除表格区域与表题行）
    for pno, page in enumerate(pdf, start=1):
        excl = page_exclusions.get(pno, [])
        d = page.get_text("dict")
        for b in d.get("blocks", []):
            for ln in b.get("lines", []):
                txt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                if not txt:
                    continue
                lx0, ly0, lx1, ly1 = ln["bbox"]
                cx, cy = (lx0 + lx1) / 2, (ly0 + ly1) / 2
                inside = any(
                    ex[0] - 2 <= cx <= ex[2] + 2 and ex[1] - 1 <= cy <= ex[3] + 1
                    for ex in excl
                )
                if inside:
                    continue
                prose_lines.append(txt)
                prose_pages.append(pno)

    # 生成表格块
    table_blocks: list[ParsedBlock] = []
    for idx, group in enumerate(logical, start=1):
        head = group[0]
        end_page = group[-1].page
        caption = head.caption or f"表{head.table_no}"
        header_text = " | ".join(head.header_labels)
        lines = [f"表名：{caption}", f"表头：{header_text}"]
        line_pages = [head.page, head.page]
        for frag in group:
            for r in frag.rows:
                lines.append(" | ".join(r))
                line_pages.append(frag.page)
        for frag in group:
            for n in frag.notes:
                lines.append(n)
                line_pages.append(frag.page)
        table_blocks.append(
            ParsedBlock(
                doc_id=doc.doc_id,
                page=head.page,
                page_end=end_page if end_page > head.page else None,
                title_path=[],
                content="\n".join(lines),
                kind="table",
                table_id=f"{doc.doc_id}__t{idx}",
                source_url=doc.source_url,
                title=doc.title,
                line_pages=line_pages,
            )
        )
    return prose_lines, prose_pages, table_blocks
