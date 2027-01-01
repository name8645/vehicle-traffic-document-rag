"""图像质量门禁：模糊/过曝/过暗/倾斜/像素炸弹前置检查。

不让模糊或恶意超大图进入 VLM 造成幻觉或内存暴涨；先判输入能不能用，再决定是否分析。
"""
from __future__ import annotations

from pathlib import Path

from app.evidence.models import ImageQualityReport

MAX_PIXELS = 50_000_000
MAX_SIDE = 12_000


def check_image_quality(image: Any) -> ImageQualityReport:
    import cv2
    import numpy as np
    from PIL import Image

    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            w, h = im.size
            if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
                return ImageQualityReport(
                    width=w, height=h, quality_gate="fail",
                    reasons=[f"像素炸弹风险：{w}x{h}（{w * h} 像素）超过上限 {MAX_PIXELS}"],
                )
        import numpy as np
        # Windows 中文路径：cv2.imread 可能失败，改用二进制读入 + imdecode
        buf = np.fromfile(str(image), dtype=np.uint8)
        arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    else:
        pil = image.convert("RGB") if hasattr(image, "convert") else image
        h, w = getattr(pil, "size", (0, 0))[::-1] if hasattr(pil, "size") else getattr(pil, "shape", (0, 0))[:2]
        if w * h > MAX_PIXELS:
            return ImageQualityReport(width=w, height=h, quality_gate="fail", reasons=["像素超出上限"])
        arr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

    if arr is None:
        return ImageQualityReport(quality_gate="fail", reasons=["图像无法解码"])
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    skew = 0.0
    reasons: list[str] = []
    gate: str = "pass"
    if blur < 40:
        gate, _ = "warn", reasons.append(f"画面可能模糊（Laplacian 方差 {blur:.1f}）")
    if brightness < 40:
        gate, _ = "warn", reasons.append(f"画面偏暗（平均亮度 {brightness:.1f}）")
    elif brightness > 225:
        gate, _ = "warn", reasons.append(f"画面过曝（平均亮度 {brightness:.1f}）")
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, 3.14159 / 180, threshold=50, minLineLength=max(40, gray.shape[1] // 5), maxLineGap=10)
    if lines is not None and len(lines):
        angles = []
        for l in lines[:30]:
            coords = np.asarray(l).reshape(-1)
            if coords.size < 4:
                continue
            x1, y1, x2, y2 = map(float, coords[:4])
            if abs(x2 - x1) > 1:
                a = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                angles.append(min(a, abs(90 - a)))
        if angles:
            skew = float(np.median(angles))
            if skew > 10:
                gate = "warn"
                reasons.append(f"疑似倾斜 {skew:.1f}°")
    return ImageQualityReport(
        blur_score=round(blur, 2), brightness=round(brightness, 2), skew_angle=round(skew, 2),
        width=int(gray.shape[1]), height=int(gray.shape[0]), quality_gate=gate, reasons=reasons,
    )
