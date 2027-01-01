"""表格结构解析与 TEDS 自评特征：输出单元格矩阵、HTML 与归一化坐标。"""
from __future__ import annotations

import html
from typing import Any

from pydantic import BaseModel

from app.evidence.models import BoundingBox


class TableCell(BaseModel):
    row: int
    col: int
    text: str
    bbox: BoundingBox | None = None
    row_span: int = 1
    col_span: int = 1


class ParsedTable(BaseModel):
    page: int = 1
    rows: int
    cols: int
    cells: list[TableCell]
    html: str = ""
    bbox: BoundingBox | None = None


def matrix_to_html(rows: int, cols: int, cells: list[TableCell]) -> str:
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    spans: dict[tuple[int, int], tuple[int, int]] = {}
    for c in cells:
        if 0 <= c.row < rows and 0 <= c.col < cols:
            grid[c.row][c.col] = html.escape(c.text)
            spans[(c.row, c.col)] = (c.row_span, c.col_span)
    out = ["<table>"]
    skip: set[tuple[int, int]] = set()
    for r in range(rows):
        out.append("<tr>")
        for col in range(cols):
            if (r, col) in skip:
                continue
            rs, cs = spans.get((r, col), (1, 1))
            for rr in range(r, min(rows, r + rs)):
                for cc in range(col, min(cols, col + cs)):
                    skip.add((rr, cc))
            attrs = ""
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            if cs > 1:
                attrs += f' colspan="{cs}"'
            out.append(f"<td{attrs}>{grid[r][col]}</td>")
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def teds_like_score(pred: ParsedTable, gold: ParsedTable) -> float:
    """TEDS 结构+内容的近似可复算评分（单元格文本与 span 一致率）。

    与官方 TEDS 的树编辑距离不同，此处作为工程自评特征，报告需明确口径，不可冒称官方 TEDS。
    """
    def key(c: TableCell) -> tuple[Any, ...]:
        return (c.row, c.col, c.text.strip(), c.row_span, c.col_span)

    p, g = {key(c) for c in pred.cells}, {key(c) for c in gold.cells}
    if not p and not g:
        return 1.0
    return len(p & g) / max(1, len(p | g))


def parse_table_from_ocr(ocr_lines: list[Any], page: int = 1, width: int = 1000, height: int = 1000) -> ParsedTable:
    """基于 OCR 行 bbox 的 y/x 聚类构造表格矩阵（适用于规整扫描表）。"""
    if not ocr_lines:
        return ParsedTable(page=page, rows=0, cols=0, cells=[], html="<table></table>")
    ys = sorted({round(getattr(getattr(l, "bbox", None), "y0", 0.0), 2) for l in ocr_lines})
    rows: list[list[Any]] = []
    tolerance = 0.02
    for y in ys:
        band = [l for l in ocr_lines if abs(getattr(getattr(l, "bbox", None), "y0", 0.0) - y) <= tolerance]
        rows.append(sorted(band, key=lambda l: getattr(getattr(l, "bbox", None), "x0", 0.0)))
    cols = max((len(r) for r in rows), default=0)
    cells: list[TableCell] = []
    for ri, row in enumerate(rows):
        for ci, line in enumerate(row):
            b = getattr(line, "bbox", None)
            cells.append(TableCell(
                row=ri, col=ci, text=str(getattr(line, "text", "")),
                bbox=b, row_span=1, col_span=1,
            ))
    return ParsedTable(
        page=page, rows=len(rows), cols=cols, cells=cells,
        html=matrix_to_html(len(rows), cols, cells),
        bbox=BoundingBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0),
    )
