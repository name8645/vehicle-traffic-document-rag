"""车牌识别与隐私脱敏工具：HyperLPR3 可选，缺失时诚实不可用；默认掩码展示。"""
from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from app.vision.vlm_client import VisionUnavailable

_PLATE_RE = re.compile(r"^[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{5,6}$")


class PlateResult(BaseModel):
    plate: str
    masked: str
    bbox: list[float] | None = None
    confidence: float = 0.0
    model_version: str = ""


def mask_plate(plate: str) -> str:
    """保留省份简称与末两位，中间字符以 * 替换，默认脱敏展示。"""
    s = (plate or "").strip().upper()
    if len(s) <= 4:
        return "*" * len(s)
    return s[:2] + "*" * (len(s) - 4) + s[-2:]


def parse_plate_text(text: str) -> str:
    """从 OCR 文本中提取合规车牌号（支持新能源 7 位），失败返回空串。"""
    cleaned = re.sub(r"[\s\-·]", "", (text or "").upper())
    m = _PLATE_RE.search(cleaned)
    return m.group(0) if m else ""


class PlateRecognizer:
    def __init__(self, mask_plate_output: bool = True, infer_fn: Any | None = None) -> None:
        self.mask_plate_output = mask_plate_output
        self.infer_fn = infer_fn

    def status(self) -> dict[str, Any]:
        return {"available": self.infer_fn is not None or _hyperlpr_available(), "default_mask": self.mask_plate_output}

    def recognize(self, image: Any) -> list[PlateResult]:
        if self.infer_fn is not None:
            raw = self.infer_fn(image)
        else:
            if not _hyperlpr_available():
                raise VisionUnavailable("车牌识别依赖 HyperLPR3 未安装，无法识别车牌；不会猜测车牌内容")
            raw = _run_hyperlpr(image)
        out: list[PlateResult] = []
        for item in raw or []:
            plate = parse_plate_text(str(item.get("plate") or ""))
            if not plate:
                continue
            out.append(PlateResult(
                plate=plate, masked=mask_plate(plate), bbox=item.get("bbox"),
                confidence=float(item.get("confidence") or 0.0),
                model_version=str(item.get("model_version") or "hyperlpr3"),
            ))
        return out


def _hyperlpr_available() -> bool:
    try:
        import hyperlpr3  # noqa: F401
        return True
    except Exception:
        return False


def _run_hyperlpr(image: Any) -> list[dict[str, Any]]:
    import hyperlpr3

    catcher = hyperlpr3.LicensePlateCatcher()
    return list(catcher(str(image) if isinstance(image, (str,)) else image))
