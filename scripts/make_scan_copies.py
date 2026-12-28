# -*- coding: utf-8 -*-
"""
把官方文本型 PDF 渲染为“扫描件”（纯图像 PDF，无文本层），用于评测 OCR / 版面解析链路。
读取 data/raw/text/ 下指定文件 -> 输出到 data/raw/scan/，不修改源文件。

用法:
    D:/Anaconda3/python.exe scripts/make_scan_copies.py
"""
import io
import os
import random
import sys

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "data", "raw", "text")
DST_DIR = os.path.join(ROOT, "data", "raw", "scan")

# 源文件 -> 输出文件名
TARGETS = {
    "jiaoqiangxian_tiaoli.pdf": "jiaoqiangxian_scan.pdf",
    "xiaoche_tiaoli.pdf": "xiaoche_scan.pdf",
    "baofei_huishou.pdf": "baofei_huishou_scan.pdf",
}

DPI = 140
JPEG_QUALITY = 60
NOISE_SIGMA = 7.0
MAX_ROTATE = 0.7  # 度


def degrade(img: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """灰度 + 轻微旋转 + 轻度模糊 + 高斯噪声 + 泛黄，(模拟复印/扫描退化)"""
    img = img.convert("L")
    angle = rng.uniform(-MAX_ROTATE, MAX_ROTATE)
    img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))

    arr = np.asarray(img, dtype=np.float32)
    noise = np_rng.normal(0.0, NOISE_SIGMA, size=arr.shape)
    # 轻微竖向亮度渐变（扫描仪不均匀）
    h = arr.shape[0]
    grad = np.linspace(1.0, -1.0, h, dtype=np.float32)[:, None] * 6.0
    arr = np.clip(arr + noise + grad, 0, 255).astype(np.uint8)

    out = Image.fromarray(arr, mode="L")
    # 保留原文档版面尺寸，强制两倍稿 (提高 OCR 有效分辨率)
    out = out.resize((out.width * 2, out.height * 2), Image.LANCZOS)
    return out


def main() -> int:
    os.makedirs(DST_DIR, exist_ok=True)
    random.seed(20261224)
    np_rng = np.random.default_rng(20261224)
    rng = random.Random(20261224)

    for src_name, dst_name in TARGETS.items():
        src_path = os.path.join(SRC_DIR, src_name)
        if not os.path.exists(src_path):
            print(f"[skip] {src_path} 不存在")
            continue
        src = pymupdf.open(src_path)
        dst = pymupdf.open()
        for pno in range(src.page_count):
            page = src[pno]
            pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY, alpha=False)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            img = degrade(img, rng, np_rng)

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=JPEG_QUALITY)
            jpg_bytes = buf.getvalue()

            new_page = dst.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=jpg_bytes)

        out_path = os.path.join(DST_DIR, dst_name)
        dst.save(out_path, garbage=3, deflate=True)
        dst.close()
        src.close()

        # 自检：必须无文本层
        chk = pymupdf.open(out_path)
        chars = sum(len(p.get_text()) for p in chk)
        print(f"[ok] {dst_name}: {chk.page_count} 页, 可提取字符 {chars} (应为 0)")
        chk.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
