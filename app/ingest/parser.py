"""纯文本 PDF 与网页 HTML 解析。

解析留痕：标题树、每页文本长度统计（方案书 §四 解析文本）。

关键约定：
- 标题行既写入 `title_path`，也会合并进紧随其后的正文块内容，
  保证「第X条」等条款编号不因切分而脱离原文（条款可追溯）。
- 网页优先定位正文容器，排除导航 / 页脚 / 分享栏等站点噪声。
"""
from __future__ import annotations

import re
from collections import Counter

from bs4 import BeautifulSoup
from bs4.element import Tag
import pymupdf

from app.config import get_settings
from app.ingest.base import BaseParser
from app.schemas import DocumentMeta, ParsedBlock

HEADING_PATTERNS = [
    re.compile(r"^第[一二三四五六七八九十百零〇]+[章节编篇]"),
    re.compile(r"^第[一二三四五六七八九十百零\d]+条"),
    re.compile(r"^[（(][一二三四五六七八九十\d]+[)）]"),
    re.compile(r"^\d+(\.\d+)*[\s、.．]"),
]

# 单行噪声：站点面包屑、打印按钮、分享栏、版权页脚等
NOISE_PATTERNS = [
    re.compile(r"当前位置[：:]"),
    re.compile(r"^\s*(打印|关闭|返回顶部|上一篇|下一篇|字体[：:]?|大|中|小|首页|政策文件|正文|相关链接|相关文件|相关信息)\s*$"),
    re.compile(r"^\s*[>＞/|]+\s*"),
    re.compile(r"版权所有|ICP备|公安备案|网站地图|网站标识码|主办单位|承办单位|CopyRight|Copyright|All Rights Reserved"),
    re.compile(r"^\s*(分享到|扫一扫|访问量|发布日期|字体)[：:]?"),
    re.compile(r"^[\uE000-\uF8FF\s]+$"),  # 私有区图标字形
]

# PDF 网页打印版尾部从「相关链接」开始整段是站点导航，直接截断
TAIL_CUTOFF_RE = re.compile(r"^\s*(相关链接|相关文章|版权所有[：:]?\s*中华人民共和国公安部)\s*$")

# 网页正文容器候选（按优先级），命中后仅取该容器文本
WEB_MAIN_SELECTORS = [
    "#gjnr",
    ".trs_editor_view",
    ".m-article-content",
    ".article-content",
    ".body-body",
    "article",
    "#zoom",
    ".content",
]

WEB_NOISE_TAG_NAMES = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe"]
WEB_NOISE_ATTR_RE = re.compile(
    r"(nav|menu|footer|header|sidebar|breadcrumb|crumb|share|toolbar|fontsize|print|related|recommend|banner|search|login)",
    re.IGNORECASE,
)


def classify_heading(line: str) -> int:
    """返回标题层级：0=正文，1..3=标题。"""
    s = line.strip()
    if not s or len(s) > 60:
        return 0
    if HEADING_PATTERNS[0].match(s):
        return 1
    if HEADING_PATTERNS[1].match(s):
        return 2
    if HEADING_PATTERNS[2].match(s) or HEADING_PATTERNS[3].match(s):
        return 3
    return 0


def is_noise_line(line: str) -> bool:
    return any(p.search(line) for p in NOISE_PATTERNS)


def extract_title_tree(blocks: list[ParsedBlock]) -> list[dict]:
    """从解析块抽取标题树，供解析留痕与评测核对。"""
    tree: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for b in blocks:
        for title in b.title_path:
            key = (b.doc_id, title)
            if key not in seen:
                seen.add(key)
                tree.append({"level": b.title_path.index(title) + 1, "title": title, "page": b.page})
    return tree


TOC_LINE_RE = re.compile(r"^目\s*录$")
TOC_ENTRY_RE = re.compile(r"(\.{2,}|…{2,}|·{2,}|\s\d+$)")


def _lines_to_blocks(
    lines: list[str],
    doc: DocumentMeta,
    *,
    pages: list[int] | None = None,
    kind: str = "text",
    start_page: int = 1,
) -> list[ParsedBlock]:
    """把逐行文本转成带标题路径的块；标题行会并入紧随其后的正文。

    目录页处理：遇到「目录」后跳过章/节条目，直到正文（第X条或普通句）开始；
    避免目录里的章标题混入第一条正文，也不把目录本身当正文入库。
    """
    blocks: list[ParsedBlock] = []
    title_path: list[str] = []
    pending_headings: list[str] = []
    buf: list[str] = []
    buf_page = start_page
    toc_mode = False
    toc_candidate: str | None = None

    def flush() -> None:
        nonlocal buf
        if buf:
            blocks.append(
                ParsedBlock(
                    doc_id=doc.doc_id,
                    page=buf_page,
                    title_path=list(title_path),
                    content="\n".join(buf),
                    kind=kind,  # type: ignore[arg-type]
                    source_url=doc.source_url,
                    title=doc.title,
                )
            )
            buf = []

    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        page = pages[idx] if pages else start_page
        idx += 1
        line = raw.strip()
        if not line or is_noise_line(line) or TAIL_CUTOFF_RE.match(line):
            continue

        # 目录起始：目 录 / 目\n录
        if TOC_LINE_RE.match(line) or (re.match(r"^目$", line) and idx < len(lines) and re.match(r"^录$", lines[idx].strip())):
            if re.match(r"^目$", line):
                idx += 1
            toc_mode = True
            toc_candidate = None
            pending_headings = []
            continue

        if toc_mode:
            level = classify_heading(line)
            if level == 2:
                # 第X条 = 正文开始；先冲掉目录前残留块，再切换标题路径
                toc_mode = False
                flush()
                if toc_candidate:
                    title_path = [toc_candidate]
                    pending_headings.append(toc_candidate)
                    toc_candidate = None
                title_path = title_path[:1] + [line]
                pending_headings.append(line)
                continue
            if level == 1:
                toc_candidate = line
                continue
            if level == 3 or TOC_ENTRY_RE.search(line) or (len(line) <= 25 and not re.search(r"[。；，,：:！？]$", line)):
                continue
            # 普通正文行：目录结束
            toc_mode = False
            flush()
            if toc_candidate:
                title_path = [toc_candidate]
                pending_headings.append(toc_candidate)
                toc_candidate = None
            # 落入下方正文处理

        level = classify_heading(line)
        if level:
            flush()
            title_path = title_path[: level - 1] + [line]
            pending_headings.append(line)
            continue
        if not buf:
            buf_page = page
            if pending_headings:
                buf.extend(pending_headings)
                pending_headings = []
        buf.append(line)
    flush()
    # 文末最后一条若本身就是完整条款（无后续正文行），也要落块，不能丢
    if pending_headings:
        blocks.append(
            ParsedBlock(
                doc_id=doc.doc_id,
                page=pages[-1] if pages else start_page,
                title_path=list(title_path),
                content="\n".join(pending_headings),
                kind=kind,  # type: ignore[arg-type]
                source_url=doc.source_url,
                title=doc.title,
            )
        )
    return blocks


class TextPdfParser(BaseParser):
    """PyMuPDF 按页提取，保留页码与标题层级；矢量表格单独抽取并做跨页合并。"""

    def parse(self, doc: DocumentMeta) -> list[ParsedBlock]:
        from app.ingest.pdf_table import extract_pdf_tables_and_prose

        path = get_settings().raw_dir / doc.file
        pdf = pymupdf.open(path)
        lines: list[str] = []
        pages: list[int] = []
        page_stats: dict[int, int] = {}
        table_blocks: list[ParsedBlock] = []
        try:
            prose_lines, prose_pages, table_blocks = extract_pdf_tables_and_prose(pdf, doc)
            if table_blocks and prose_lines:
                lines, pages = prose_lines, prose_pages
            else:
                table_blocks = []
                for pno, page in enumerate(pdf, start=1):
                    for ln in page.get_text("text").splitlines():
                        line = ln.strip()
                        if line:
                            lines.append(line)
                            pages.append(pno)
        finally:
            pdf.close()
        for pno in sorted(set(pages)):
            page_stats[pno] = sum(len(l) for l, pg in zip(lines, pages) if pg == pno)
        self.page_stats = page_stats
        self.table_count = len(table_blocks)
        blocks = _lines_to_blocks(lines, doc, pages=pages, kind="text")
        if table_blocks:
            # 表格块独立入库，按页码顺序与正文块排列，避免与正文混切
            blocks = sorted([*blocks, *table_blocks], key=lambda b: (b.page, b.kind != "table"))
        return blocks

    @staticmethod
    def page_length_stats(blocks: list[ParsedBlock]) -> dict[int, int]:
        stats: dict[int, int] = Counter()
        for b in blocks:
            stats[b.page] += len(b.content)
        return dict(sorted(stats.items()))


class HtmlParser(BaseParser):
    """网页正文抽取：去导航、脚本、样式、页脚；table 文档可排除表格避免重复入库。"""

    def __init__(self, exclude_tables: bool = False):
        self.exclude_tables = exclude_tables

    def _select_main(self, soup: BeautifulSoup) -> Tag:
        best: Tag | None = None
        best_len = 0
        for sel in WEB_MAIN_SELECTORS:
            for el in soup.select(sel):
                text = el.get_text(" ", strip=True)
                if len(text) > best_len:
                    best, best_len = el, len(text)
            if best is not None and best_len > 200:
                break
        return best or soup.body or soup

    def parse(self, doc: DocumentMeta) -> list[ParsedBlock]:
        path = get_settings().raw_dir / doc.file
        # 直接传字节让 BeautifulSoup/UnicodeDammit 按 <meta charset> 自动识别 GBK/UTF-8，避免中文网页乱码
        soup = BeautifulSoup(path.read_bytes(), "lxml")
        for tag in soup(WEB_NOISE_TAG_NAMES):
            tag.decompose()
        main = self._select_main(soup)
        if self.exclude_tables:
            for table in main.find_all("table"):
                table.decompose()
        # 去掉导航/分享/页脚类容器（保留正文容器本身）
        for el in list(main.find_all(["div", "section", "ul", "span"])):
            if el is main or not isinstance(el, Tag) or el.parent is None or el.attrs is None:
                continue
            try:
                attrs = " ".join([str(el.get("id") or ""), " ".join(map(str, el.get("class") or []))])
                if attrs.strip() and WEB_NOISE_ATTR_RE.search(attrs) and len(el.get_text(strip=True)) < 80:
                    el.decompose()
            except Exception:
                continue
        title_tag = soup.title.get_text(strip=True) if soup.title else ""
        title = title_tag or doc.title
        lines = [ln.strip() for ln in main.get_text("\n").splitlines() if ln.strip()]
        return _lines_to_blocks(lines, doc, kind="text", start_page=1)
