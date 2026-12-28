# -*- coding: utf-8 -*-
"""OCR 字符准确率抽样（方案书 §四 解析扫描件：识别前后对照样例 + 字符准确率抽样）。

方法：取有文本层的官方 PDF 页面，经与 scripts/make_scan_copies.py 相同的退化处理
（灰度 + 微旋转 + 模糊 + 噪声 + JPEG 压缩）渲染成图片，再走 ScanPdfOcr 同一 OCR 链路，
与原始文本层逐字符比对（去空白后 Levenshtein 距离），计算 1 - CER。
留痕输出：data/processed/ocr_accuracy.json（含抽样页识别前后对照）。

用法:
    D:/Anaconda3/python.exe scripts/ocr_accuracy.py
    D:/Anaconda3/python.exe scripts/ocr_accuracy.py --doc text__163_jifen --pages 2,3,4
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.ingest.ocr import ScanPdfOcr  # noqa: E402


def degrade_page(pdf_page, dpi: int = 200, seed: int = 20261224) -> np.ndarray:
    """与 make_scan_copies.py 同风格的退化：灰度、微旋转、模糊、高斯噪声、JPEG 60。"""
    pix = pdf_page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    img = Image.fromarray(arr).convert("L")
    rng = random.Random(seed)
    img = img.rotate(rng.uniform(-0.6, 0.6), resample=Image.BICUBIC, expand=False, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    arr = np.asarray(img).astype(np.float32) + np.random.default_rng(seed).normal(0, 6, (img.height, img.width))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=60)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", default="text__163_jifen")
    ap.add_argument("--pages", default="2,3,4")
    ap.add_argument("--max-chars", type=int, default=1200)
    args = ap.parse_args()

    from app.ingest.base import load_manifest

    settings = get_settings()
    doc = next((d for d in load_manifest() if d.doc_id == args.doc), None)
    if doc is None:
        print(f"未找到文档：{args.doc}")
        return 1
    page_nos = [int(x) for x in args.pages.split(",")]
    ocr = ScanPdfOcr()
    results = []
    with pymupdf.open(settings.raw_dir / doc.file) as pdf:
        for pno in page_nos:
            if pno < 1 or pno > len(pdf):
                continue
            page = pdf[pno - 1]
            ref = normalize(page.get_text("text"))
            img = degrade_page(page)
            raw = ocr._ocr_page_from_array(img) if hasattr(ocr, "_ocr_page_from_array") else None
            if raw is None:
                # 复用引擎：把 ndarray 直接送 RapidOCR
                engine = ocr._get_engine()
                result, _ = engine(img)
                raw = []
                for item in result or []:
                    box, text, score = item[0], str(item[1]), float(item[2])
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                    raw.append(([min(xs), min(ys), max(xs), max(ys)], text.strip(), score))
            lines = ocr._cluster_lines([r for r in raw if r[2] >= ocr.min_conf])
            hyp = normalize("".join(t for t, _ in lines))
            ref_cmp, hyp_cmp = ref[: args.max_chars], hyp[: args.max_chars]
            dist = edit_distance(ref_cmp, hyp_cmp)
            cer = dist / max(1, len(ref_cmp))
            results.append(
                {
                    "page": pno,
                    "ref_chars": len(ref_cmp),
                    "ocr_chars": len(hyp_cmp),
                    "edit_distance": dist,
                    "cer": round(cer, 4),
                    "char_accuracy": round(1 - cer, 4),
                    "avg_confidence": round(sum(c for _, c in lines) / max(1, len(lines)), 4),
                    "ref_sample": ref_cmp[:200],
                    "ocr_sample": hyp_cmp[:200],
                }
            )
    if not results:
        print("无有效抽样页")
        return 1
    avg_acc = round(sum(r["char_accuracy"] for r in results) / len(results), 4)
    avg_cer = round(sum(r["cer"] for r in results) / len(results), 4)
    out = {
        "source_doc": args.doc,
        "degradation": "gray + rotate(±0.6°) + gaussian blur(0.6) + noise(σ=6) + JPEG60",
        "pages": results,
        "avg_char_accuracy": avg_acc,
        "avg_cer": avg_cer,
    }
    out_path = settings.processed_dir / "ocr_accuracy.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        print(f"page {r['page']}: ref={r['ref_chars']} ocr={r['ocr_chars']} CER={r['cer']:.4f} 准确率={r['char_accuracy']:.2%} 置信度={r['avg_confidence']}")
    print(f"平均字符准确率={avg_acc:.2%}  → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
