"""统一证据层：文本句、版面 bbox、图像区域、视频时间段共用一套数据契约。"""
from app.evidence.models import (
    BoundingBox,
    DetBox,
    EvidenceItem,
    EvidenceRef,
    ImageQualityReport,
    OcrLine,
    TimeSpan,
    VideoEvent,
)

__all__ = [
    "BoundingBox",
    "DetBox",
    "EvidenceItem",
    "EvidenceRef",
    "ImageQualityReport",
    "OcrLine",
    "TimeSpan",
    "VideoEvent",
]
