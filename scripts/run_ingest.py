# -*- coding: utf-8 -*-
"""一键离线入库：解析 -> 清洗 -> 切分 -> 向量索引 + BM25 索引。

用法:
    D:/Anaconda3/python.exe scripts/run_ingest.py
    D:/Anaconda3/python.exe scripts/run_ingest.py --doc-ids text__162_mps,scan__146_shigu
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ingest.pipeline import IngestPipeline  # noqa: E402
from app.retrieval.bm25_index import BM25Index  # noqa: E402
from app.retrieval.vector_store import VectorStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc-ids", help="逗号分隔的 doc_id，默认全量")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    doc_ids = [x.strip() for x in args.doc_ids.split(",")] if args.doc_ids else None

    chunks, report = IngestPipeline(doc_ids=doc_ids, force=args.force).run()
    print(f"切分完成：{len(chunks)} chunks，{len(report['stats'])} 篇文档")
    for e in report["errors"]:
        print("  [skip]", e)

    if chunks:
        VectorStore().rebuild(chunks)
        BM25Index().build(chunks)
        print("索引已写入 data/index/（向量 + BM25）")
    else:
        print("无可用 chunk，跳过索引构建")


if __name__ == "__main__":
    main()
