"""离线入库线编排：解析 -> 清洗 -> 结构感知切分 -> 落盘 chunks.jsonl。

向量与 BM25 索引由 scripts/run_ingest.py 在本阶段之后构建。
留痕文件：
- data/processed/chunks.jsonl
- data/processed/ingest_stats.json（每篇解析/清洗/切分统计、错误清单）
- data/processed/parse_samples.json（标题树、表格还原样例、OCR 置信度抽样）
"""
from __future__ import annotations

import json
import uuid  # noqa: F401  (保留给外部任务扩展)
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.ingest.base import BaseParser, load_manifest
from app.ingest.chunker import ChunkStats, StructureAwareChunker
from app.ingest.cleaner import Cleaner
from app.ingest.ocr import IMAGE_SUFFIXES, ImageOcrParser, ScanPdfOcr
from app.ingest.parser import HtmlParser, TextPdfParser, extract_title_tree
from app.ingest.table_parser import HtmlTableParser
from app.schemas import Chunk, DocumentMeta, ParsedBlock


def select_parsers(doc: DocumentMeta) -> list[BaseParser]:
    if doc.type == "text":
        return [TextPdfParser()]
    if doc.type == "scan":
        if not get_settings().ocr_enabled:
            return []
        if Path(doc.file).suffix.lower() in IMAGE_SUFFIXES:
            return [ImageOcrParser()]
        return [ScanPdfOcr()]
    if doc.type == "table":
        # 表格块由 HtmlTableParser 还原；正文说明由 HtmlParser 抽取并排除表格，避免重复入库
        return [HtmlTableParser(), HtmlParser(exclude_tables=True)]
    return [HtmlParser()]


class IngestPipeline:
    def __init__(
        self,
        doc_ids: list[str] | None = None,
        force: bool = False,
        extra_docs: list[DocumentMeta] | None = None,
        progress_cb=None,
    ):
        self.settings = get_settings()
        self.doc_ids = set(doc_ids) if doc_ids else None
        self.force = force
        self.extra_docs = list(extra_docs or [])
        self.progress_cb = progress_cb
        self.cleaner = Cleaner()
        self.chunker = StructureAwareChunker()

    def _existing_outputs(self) -> tuple[list[Chunk], dict, dict]:
        """增量入库时保留未选中文档的旧 chunk 与统计。"""
        chunks: list[Chunk] = []
        per_doc: dict = {}
        title_trees: dict = {}
        chunks_path = self.settings.processed_dir / "chunks.jsonl"
        stats_path = self.settings.processed_dir / "ingest_stats.json"
        if chunks_path.exists():
            with chunks_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        c = Chunk.model_validate_json(line)
                        if self.doc_ids is None or c.doc_id not in self.doc_ids:
                            chunks.append(c)
        if stats_path.exists():
            try:
                old = json.loads(stats_path.read_text(encoding="utf-8"))
                per_doc = {
                    k: v for k, v in (old.get("per_doc") or {}).items()
                    if self.doc_ids is None or k not in self.doc_ids
                }
                title_trees = {
                    k: v for k, v in (old.get("title_trees") or {}).items()
                    if self.doc_ids is None or k not in self.doc_ids
                }
            except (json.JSONDecodeError, OSError):
                pass
        return chunks, per_doc, title_trees

    def run(self) -> tuple[list[Chunk], dict]:
        manifest = load_manifest()
        merged = {m.doc_id: m for m in manifest}
        for d in self.extra_docs:
            merged[d.doc_id] = d
        docs = list(merged.values())
        if self.doc_ids is not None:
            docs = [d for d in docs if d.doc_id in self.doc_ids]
        total_docs = len(docs)
        done_docs = 0

        def _tick(doc_id: str) -> None:
            nonlocal done_docs
            done_docs += 1
            if self.progress_cb is not None:
                try:
                    self.progress_cb(done_docs, total_docs, doc_id)
                except Exception:
                    pass

        all_chunks: list[Chunk] = []
        per_doc: dict[str, dict] = {}
        title_trees: dict[str, list[dict]] = {}
        parse_samples: dict[str, dict] = {}
        if self.doc_ids is not None and not self.force:
            all_chunks, per_doc, title_trees = self._existing_outputs()

        errors: list[str] = []
        for doc in docs:
            try:
                blocks: list[ParsedBlock] = []
                parsers = select_parsers(doc)
                if not parsers:
                    errors.append(f"{doc.doc_id}: OCR 已关闭（OCR_ENABLED=false），跳过")
                    _tick(doc.doc_id)
                    continue
                table_blocks: list[ParsedBlock] = []
                ocr_conf: dict[int, float] = {}
                for parser in parsers:
                    parsed = parser.parse(doc)
                    blocks.extend(parsed)
                    if isinstance(parser, HtmlTableParser):
                        table_blocks.extend(parsed)
                    if isinstance(parser, (ScanPdfOcr, ImageOcrParser)):
                        ocr_conf = dict(getattr(parser, "page_confidence", {}) or {})
                cleaned, clean_stats = self.cleaner.clean(blocks)
                chunks, chunk_stats = self.chunker.chunk(cleaned, doc_type=doc.type)
                # 清洗过滤后可能整篇为空，视为解析失败而非静默成功
                if not chunks:
                    errors.append(f"{doc.doc_id}: 解析结果为空")
                    _tick(doc.doc_id)
                    continue
                title_trees[doc.doc_id] = extract_title_tree(blocks)
                all_chunks.extend(chunks)
                per_doc[doc.doc_id] = {
                    "title": doc.title,
                    "type": doc.type,
                    "pages": doc.pages,
                    "blocks": len(blocks),
                    "chunks": chunk_stats.total,
                    "text_chunks": chunk_stats.text_chunks,
                    "table_chunks": chunk_stats.table_chunks,
                    "ocr_chunks": chunk_stats.ocr_chunks,
                    "median_chars": chunk_stats.median_chars,
                    "min_chars": chunk_stats.min_chars,
                    "max_chars": chunk_stats.max_chars,
                    "clean": {
                        "before_chars": clean_stats.before_chars,
                        "after_chars": clean_stats.after_chars,
                        "removed_lines": clean_stats.removed_lines,
                        "merged_lines": clean_stats.merged_lines,
                        "removed_ratio": clean_stats.removed_ratio,
                    },
                    "length_histogram": chunk_stats.length_histogram,
                    "tables": getattr(parsers[0], "table_stats", []) if doc.type == "table" else [],
                    "ocr_confidence": {
                        "avg": round(sum(ocr_conf.values()) / len(ocr_conf), 4) if ocr_conf else None,
                        "pages": len(ocr_conf),
                    },
                }
                sample: dict = {
                    "title_tree_head": title_trees[doc.doc_id][:8],
                }
                if table_blocks:
                    sample["table_sample"] = table_blocks[0].content[:600]
                if doc.type == "text":
                    sample["page_text_chars_head"] = dict(
                        list(TextPdfParser.page_length_stats(blocks).items())[:5]
                    )
                if ocr_conf:
                    sample["ocr_page_confidence"] = {str(k): round(v, 4) for k, v in list(ocr_conf.items())[:5]}
                parse_samples[doc.doc_id] = sample
                _tick(doc.doc_id)
            except NotImplementedError as e:
                errors.append(f"{doc.doc_id}: 待实现 - {e}")
                _tick(doc.doc_id)
            except Exception as e:  # 单份失败不阻断全量
                errors.append(f"{doc.doc_id}: {type(e).__name__}: {e}")
                _tick(doc.doc_id)

        self._write_outputs(all_chunks, per_doc, title_trees, parse_samples, errors)
        return all_chunks, {
            "stats": per_doc,
            "title_trees": title_trees,
            "errors": errors,
            "parse_samples": parse_samples,
        }

    def _write_outputs(
        self,
        chunks: list[Chunk],
        stats: dict,
        title_trees: dict,
        parse_samples: dict,
        errors: list[str],
    ) -> None:
        out_dir = self.settings.processed_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(c.model_dump_json() + "\n")
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "chunk_count": len(chunks),
            "doc_count": len(stats),
            "errors": errors,
            "per_doc": stats,
            "title_trees": title_trees,
        }
        (out_dir / "ingest_stats.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "parse_samples.json").write_text(
            json.dumps(parse_samples, ensure_ascii=False, indent=2), encoding="utf-8"
        )
