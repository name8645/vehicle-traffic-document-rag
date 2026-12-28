"""表格结构还原（方案书 §四 解析表格）。

表格单独成块，不与正文混；输出「表头 + 行」文本，保留列语义。
留痕：表格转文本样例、表头完整性统计（见 ingest_stats.json 的 tables 字段）。

处理要点：
- 过滤站点布局表 / 单行导航表 / 元数据信息表，只保留数据表；
- 自动跳过首行合并标题行，定位真正的表头行；
- 展开 colspan / rowspan，保证「每行 列数 = 表头列数」。
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup

from app.config import get_settings
from app.ingest.base import BaseParser
from app.schemas import DocumentMeta, ParsedBlock

# 页面元信息表（索引号 / 发布机构等）不是数据表
META_HEADER_RE = re.compile(r"索引号|发布机构|主题分类|发布日期|成文日期|公开方式")


def _cell_text(cell) -> str:
    return " ".join(cell.get_text(" ", strip=True).split())


def extract_rows(table) -> list[list[str]]:
    """逐行抽取单元格文本，展开 colspan / rowspan 为规整矩阵。"""
    rows: list[list[str]] = []
    pending: dict[int, tuple[int, str]] = {}  # col -> (剩余行数, 文本)
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False) or tr.find_all(["th", "td"])
        if not cells:
            continue
        row: list[str] = []
        col = 0
        # 独占整行的单个合并单元格是表题行，保留为单列，避免被当成列数完整的表头
        if len(cells) == 1 and cells[0].get("colspan"):
            try:
                span = int(cells[0].get("colspan") or 1)
            except ValueError:
                span = 1
            if span >= 2:
                rows.append([_cell_text(cells[0])])
                continue
        for cell in cells:
            while col in pending and pending[col][0] > 0:
                row.append(pending[col][1])
                col += 1
            text = _cell_text(cell)
            try:
                colspan = max(1, int(cell.get("colspan") or 1))
                rowspan = max(1, int(cell.get("rowspan") or 1))
            except (TypeError, ValueError):
                colspan, rowspan = 1, 1
            for _ in range(colspan):
                row.append(text)
                if rowspan > 1:
                    pending[col] = (rowspan, text)
                col += 1
        # 补齐本行尚未被 rowspan 占位的尾列
        max_cols = max([col] + [c + 1 for c, (n, _) in pending.items() if n > 0])
        for c in range(col, max_cols):
            if c in pending and pending[c][0] > 0:
                row.append(pending[c][1])
            else:
                row.append("")
        if any(x.strip() for x in row):
            rows.append(row)
        for c in list(pending):
            left, txt = pending[c]
            if left - 1 <= 0:
                del pending[c]
            else:
                pending[c] = (left - 1, txt)
    return rows


def _normalize_width(rows: list[list[str]]) -> list[list[str]]:
    width = max(len(r) for r in rows)
    return [r + [""] * (width - len(r)) for r in rows]


def table_to_block(
    rows: list[list[str]], doc: DocumentMeta, tid: int, title: str, caption: str = ""
) -> ParsedBlock | None:
    """把规整矩阵还原为「表头 + 行」文本块；非数据表返回 None。"""
    if len(rows) < 2:
        return None
    rows = _normalize_width(rows)
    # 定位表头：第一行含 >=2 个非空单元格的行
    header_idx = next((i for i, r in enumerate(rows) if sum(1 for c in r if c.strip()) >= 2), None)
    if header_idx is None:
        return None
    caption_rows = [r for r in rows[:header_idx] if any(c.strip() for c in r)]
    header = rows[header_idx]
    data_rows = [r for r in rows[header_idx + 1 :] if any(c.strip() for c in r)]
    if not data_rows:
        return None
    header_text = " | ".join(header)
    if META_HEADER_RE.search(header_text):
        return None
    # 排除「键值对」布局表：表头与首行都是 键：值 形式
    nonempty_header = [c.strip() for c in header if c.strip()]
    if all(c.endswith(("：", ":")) for c in nonempty_header):
        return None

    lines: list[str] = []
    table_title = caption or (caption_rows[0][0] if caption_rows and caption_rows[0][0].strip() else "")
    if table_title:
        lines.append(f"表名：{table_title}")
    lines.append("表头：" + header_text)
    lines += [" | ".join(r) for r in data_rows]
    content = "\n".join(lines)
    if len(content) < 20:
        return None
    return ParsedBlock(
        doc_id=doc.doc_id,
        page=1,
        title_path=[title, f"表格{tid}"],
        content=content,
        kind="table",
        table_id=f"{doc.doc_id}__t{tid}",
        source_url=doc.source_url,
        title=title,
    )


class HtmlTableParser(BaseParser):
    """把 HTML 中的数据 <table> 逐个还原为独立 ParsedBlock。"""

    def parse(self, doc: DocumentMeta) -> list[ParsedBlock]:
        path = get_settings().raw_dir / doc.file
        soup = BeautifulSoup(path.read_bytes(), "lxml")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else doc.title
        blocks: list[ParsedBlock] = []
        table_stats: list[dict] = []
        for table in soup.find_all("table"):
            rows = extract_rows(table)
            if len(rows) < 2:
                continue
            # 表题：取表格前最近的 caption / 标题元素
            caption = ""
            cap_tag = table.find("caption")
            if cap_tag and _cell_text(cap_tag):
                caption = _cell_text(cap_tag)
            block = table_to_block(rows, doc, len(blocks) + 1, title, caption)
            if block is None:
                continue
            blocks.append(block)
            body_lines = block.content.splitlines()
            header_line = next((ln for ln in body_lines if ln.startswith("表头：")), body_lines[0])
            table_stats.append(
                {
                    "table_id": block.table_id,
                    "rows": len(rows) - 1,
                    "header": header_line[:160],
                    "columns": len(rows[0]),
                    "chars": len(block.content),
                }
            )
        self.table_stats = table_stats
        return blocks
