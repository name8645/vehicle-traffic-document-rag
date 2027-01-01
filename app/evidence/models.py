"""证据与视觉感知统一数据契约（计划书 §4.3、§5）。

坐标统一归一化到 0–1，前端按原图/预览图尺寸缩放渲染，避免分辨率差异造成偏移。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SourceType = Literal["kb_pdf", "attachment_img", "attachment_pdf", "video", "audio", "computed"]


class BoundingBox(BaseModel):
    """归一化坐标框 [x0, y0, x1, y1]，左上原点。"""

    x0: float = Field(..., ge=0.0, le=1.0)
    y0: float = Field(..., ge=0.0, le=1.0)
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    label: str = ""
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("x1")
    @classmethod
    def _check_x(cls, v: float, info: Any) -> float:
        x0 = (info.data or {}).get("x0")
        if x0 is not None and v < x0:
            raise ValueError("x1 必须不小于 x0")
        return v

    @field_validator("y1")
    @classmethod
    def _check_y(cls, v: float, info: Any) -> float:
        y0 = (info.data or {}).get("y0")
        if y0 is not None and v < y0:
            raise ValueError("y1 必须不小于 y0")
        return v

    @classmethod
    def from_pixels(
        cls, x0: float, y0: float, x1: float, y1: float, width: int, height: int,
        label: str = "", confidence: float | None = None,
    ) -> "BoundingBox":
        if width <= 0 or height <= 0:
            raise ValueError("图像宽高必须为正数")
        return cls(
            x0=min(1.0, max(0.0, float(x0) / width)),
            y0=min(1.0, max(0.0, float(y0) / height)),
            x1=min(1.0, max(0.0, float(x1) / width)),
            y1=min(1.0, max(0.0, float(y1) / height)),
            label=label,
            confidence=confidence,
        )

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            int(round(self.x0 * width)), int(round(self.y0 * height)),
            int(round(self.x1 * width)), int(round(self.y1 * height)),
        )

    def iou(self, other: "BoundingBox") -> float:
        ix0, iy0 = max(self.x0, other.x0), max(self.y0, other.y0)
        ix1, iy1 = min(self.x1, other.x1), min(self.y1, other.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        area_a = max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)
        area_b = max(0.0, other.x1 - other.x0) * max(0.0, other.y1 - other.y0)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def as_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]


class TimeSpan(BaseModel):
    start_s: float = Field(..., ge=0.0)
    end_s: float = Field(..., ge=0.0)

    @field_validator("end_s")
    @classmethod
    def _check_end(cls, v: float, info: Any) -> float:
        start = (info.data or {}).get("start_s")
        if start is not None and v < start:
            raise ValueError("end_s 必须不小于 start_s")
        return v

    @property
    def label(self) -> str:
        def fmt(sec: float) -> str:
            sec = max(0, int(round(sec)))
            return f"{sec // 60:02d}:{sec % 60:02d}"
        return f"[{fmt(self.start_s)} - {fmt(self.end_s)}]"


class OcrLine(BaseModel):
    text: str
    bbox: BoundingBox
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    region: Literal["title", "body", "table", "stamp", "unknown"] = "unknown"
    page: int = 1


class DetBox(BaseModel):
    label: str
    conf: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox
    model_version: str = ""


class ImageQualityReport(BaseModel):
    blur_score: float = 0.0
    brightness: float = 0.0
    skew_angle: float = 0.0
    width: int = 0
    height: int = 0
    quality_gate: Literal["pass", "warn", "fail"] = "pass"
    reasons: list[str] = Field(default_factory=list)


class VideoEvent(BaseModel):
    start_s: float
    end_s: float
    labels: list[str] = Field(default_factory=list)
    ocr_text: str = ""
    best_frame_s: float = 0.0
    confidence: float = 0.0
    evidence_id: str = ""


class EvidenceItem(BaseModel):
    """统一证据对象：任何视觉/文本/计算结论都必须能回溯到具体记录。"""

    evidence_id: str
    source_type: SourceType
    trace_id: str = ""
    doc_id: str = ""
    page: int | None = None
    bbox: BoundingBox | None = None
    time_span: TimeSpan | None = None
    text: str = ""
    quote_span: str = ""
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    model_name: str = ""
    model_version: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class EvidenceRef(BaseModel):
    """答案引用与 EvidenceItem 的绑定关系。"""

    citation_index: int
    evidence_id: str
    claim: str = ""
    verified: bool = False
