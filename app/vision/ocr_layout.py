"""OCR 版面提取：保留每行 (text, bbox, confidence) 并做轻量区域分类。

沿用已安装的 RapidOCR ONNX Runtime，不新增重量级依赖；bbox 统一归一化为 BoundingBox。
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from app.evidence.models import BoundingBox, OcrLine

_ENGINE: Any | None = None
_LOCK = threading.Lock()


def _get_engine() -> Any:
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as exc:
                raise RuntimeError("RapidOCR 未安装，无法执行版面 OCR") from exc
            _ENGINE = RapidOCR()
        return _ENGINE


def _classify_region(box: BoundingBox, height: float, width: float, text: str, has_lines: bool) -> str:
    h = box.y1 - box.y0
    if box.y0 < 0.14 and (h > 0.035 or box.x0 + box.x1 < width * 0.95):
        return "title"
    if any(k in text for k in ("印章", "盖章", "专用章")) and box.x0 > 0.55:
        return "stamp"
    if has_lines and 0.12 < box.y0 < 0.9:
        return "table"
    return "body"


def extract_ocr_layout(image: Any, page: int = 1, min_conf: float = 0.3) -> list[OcrLine]:
    """输入文件路径 / PIL / numpy 图像，返回带归一化 bbox 的文本行列表。"""
    from PIL import Image

    width = height = 0
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            width, height = im.size
        arg: Any = str(image)
    elif hasattr(image, "size"):
        width, height = image.size
        arg = image
    else:
        arg = image  # numpy ndarray
        height, width = getattr(arg, "shape", (0, 0))[:2]

    results, _ = _get_engine()(arg)
    lines: list[OcrLine] = []
    if width <= 0 or height <= 0:
        return lines
    has_lines = False
    try:
        import cv2
        import numpy as np

        if isinstance(image, (str, Path)):
            arr = cv2.imdecode(np.fromfile(str(image), dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            arr = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
        if arr is not None:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
            edges = cv2.Canny(gray, 50, 150)
            lines_h = cv2.HoughLinesP(edges, 1, 3.14159 / 180, threshold=60, minLineLength=max(30, width // 8), maxLineGap=6)
            has_lines = bool(lines_h is not None and len(lines_h) >= 3)
    except Exception:
        has_lines = False

    for item in results or []:
        if len(item) < 3:
            continue
        poly, text, conf = item[0], str(item[1]), float(item[2])
        if not text.strip() or conf < min_conf:
            continue
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        box = BoundingBox.from_pixels(min(xs), min(ys), max(xs), max(ys), width, height, label="ocr", confidence=conf)
        region = _classify_region(box, height, width, text, has_lines)
        lines.append(OcrLine(text=text.strip(), bbox=box, confidence=conf, region=region, page=page))
    return lines


def to_plain_text(lines: list[OcrLine]) -> str:
    """按版面行位置从上到下、从左到右拼装纯文本，兼容旧 OCR 下游。"""
    ordered = sorted(lines, key=lambda l: (l.page, round(l.bbox.y0, 2), l.bbox.x0))
    return "\n".join(l.text for l in ordered)
