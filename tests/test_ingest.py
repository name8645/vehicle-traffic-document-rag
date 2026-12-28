"""解析 / 清洗 / 切分 单元测试。"""
from __future__ import annotations

from bs4 import BeautifulSoup

from app.ingest.base import load_manifest
from app.ingest.chunker import StructureAwareChunker, _split_long_text
from app.ingest.cleaner import Cleaner
from app.ingest.ocr import ScanPdfOcr
from app.ingest.parser import (
    HtmlParser,
    TextPdfParser,
    _lines_to_blocks,
    classify_heading,
    is_noise_line,
)
from app.ingest.table_parser import extract_rows, table_to_block
from app.schemas import DocumentMeta, ParsedBlock


def _doc(doc_type="text", file="text/163_jifen.pdf", title="测试文档") -> DocumentMeta:
    return DocumentMeta(doc_id="text__test", title=title, type=doc_type, file=file)


def test_classify_heading_levels():
    assert classify_heading("第一章 总则") == 1
    assert classify_heading("第一条 为了规范机动车驾驶证申领") == 2
    assert classify_heading("（一）身份证明") == 3
    assert classify_heading("1. 机动车所有人身份证明") == 3
    assert classify_heading("这是一段普通正文内容。") == 0
    # 超长行不视为标题
    assert classify_heading("第一条 " + "很长" * 40) == 0


def test_noise_lines_filtered():
    assert is_noise_line("当前位置：")
    assert is_noise_line("版权所有：中华人民共和国公安部")
    assert is_noise_line("> 正文")
    assert not is_noise_line("第一条 机动车所有人应当向登记地车辆管理所申请注册登记。")


def test_heading_kept_in_content():
    lines = [
        "第一章 总则",
        "第一条 为了维护道路交通秩序，制定本法。",
        "为了维护道路交通秩序，制定本法。",
        "第二条 中华人民共和国境内的车辆驾驶人应当遵守本法。",
        "车辆驾驶人应当遵守本法。",
        "第二章 附则",
        "第三条 本法自施行之日起生效。",
    ]
    blocks = _lines_to_blocks(lines, _doc())
    body = "\n".join(b.content for b in blocks)
    # 条款编号不能只停留在 title_path，必须保留在可检索正文中
    for clause in ("第一条", "第二条", "第三条"):
        assert clause in body
    assert blocks[0].title_path[0] == "第一章 总则"


def test_cleaner_does_not_break_table():
    block = ParsedBlock(
        doc_id="table__x",
        page=1,
        title_path=["收费表", "表格1"],
        content="表头：项目 | 标准\n号牌 | 100元\n行驶证 | 10元",
        kind="table",
        table_id="table__x__t1",
    )
    cleaned, stats = Cleaner().clean_block(block)
    assert cleaned.content.splitlines() == block.content.splitlines()
    assert stats["merged_lines"] == 0


def test_cleaner_merges_broken_lines_and_drops_page_number():
    block = ParsedBlock(
        doc_id="text__x",
        page=1,
        content="第一条 为了规范\n机动车登记\n- 3 -\n版权所有：某网站",
        title_path=["第一章"],
    )
    cleaned, stats = Cleaner().clean_block(block)
    assert "第一条 为了规范机动车登记" in cleaned.content
    assert "- 3 -" not in cleaned.content
    assert stats["removed_lines"] >= 2


def test_table_extract_colspan_rowspan_and_skip_layout():
    html = """
    <table><tr><td>设为首页 | 收藏本站</td></tr></table>
    <table>
      <tr><td colspan="3">某市收费项目公示</td></tr>
      <tr><th>项目</th><th>单位</th><th>标准</th></tr>
      <tr><td rowspan="2">号牌费</td><td>副</td><td>100</td></tr>
      <tr><td>面</td><td>50</td></tr>
    </table>
    """
    soup = BeautifulSoup(html, "lxml")
    tables = soup.find_all("table")
    assert extract_rows(tables[0]) == [["设为首页 | 收藏本站"]]
    assert table_to_block(extract_rows(tables[0]), _doc("table", "table/x.html"), 1, "t") is None
    rows = extract_rows(tables[1])
    block = table_to_block(rows, _doc("table", "table/x.html"), 1, "t")
    assert block is not None
    lines = block.content.splitlines()
    assert lines[0] == "表名：某市收费项目公示"
    assert lines[1] == "表头：项目 | 单位 | 标准"
    assert lines[2] == "号牌费 | 副 | 100"
    assert lines[3] == "号牌费 | 面 | 50"


def test_meta_table_skipped():
    rows = [["索引号：", "123"], ["发布机构：", "某局"], ["名称", "收费"]]
    assert table_to_block(rows, _doc("table", "table/x.html"), 1, "t") is None


def test_split_long_text_overlap():
    text = "。".join(f"第{i}句内容用于测试切分逻辑" for i in range(80)) + "。"
    pieces = _split_long_text(text, 200, 20)
    assert len(pieces) > 1
    assert all(len(p) <= 220 for p in pieces)


def test_chunker_table_independent_and_unique_ids():
    blocks = [
        ParsedBlock(doc_id="d", page=1, title_path=["章"], content="正文" * 100, title="t"),
        ParsedBlock(doc_id="d", page=1, title_path=["章", "表1"], content="表头：a | b\n1 | 2", kind="table", table_id="d__t1", title="t"),
        ParsedBlock(doc_id="d", page=1, title_path=["章"], content="后续正文" * 60, title="t"),
    ]
    chunks, stats = StructureAwareChunker().chunk(blocks, doc_type="table")
    assert stats.table_chunks == 1
    table_chunks = [c for c in chunks if c.kind == "table"]
    assert len(table_chunks) == 1 and table_chunks[0].table_id == "d__t1"
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_text_pdf_parser_real_doc_keeps_article_numbers():
    doc = next(d for d in load_manifest() if d.doc_id == "text__163_jifen")
    blocks = TextPdfParser().parse(doc)
    assert blocks
    joined = "\n".join(b.content for b in blocks)
    assert "第三条" in joined and "记分周期为十二个月" in joined
    assert not any("版权所有" in b.content for b in blocks)


def test_html_parser_main_container_and_table_exclusion():
    doc = next(d for d in load_manifest() if d.doc_id == "table__beijing_zhunjia_chexing")
    blocks = HtmlParser(exclude_tables=True).parse(doc)
    assert all("大型客车 | A1" not in b.content for b in blocks)


def test_ocr_line_clustering():
    items = [
        ([0, 10, 50, 30], "第一条", 0.9),
        ([60, 12, 200, 32], "为了规范", 0.8),
        ([0, 60, 100, 80], "第二行", 0.95),
    ]
    lines = ScanPdfOcr._cluster_lines(items)
    assert len(lines) == 2
    assert lines[0][0] == "第一条为了规范"
