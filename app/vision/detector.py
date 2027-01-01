"""交通目标/标志检测工具：Ultralytics YOLO 懒加载 + 纯 Python NMS 后处理。

权重不存在时明确抛出 VisionUnavailable，不伪造检测框；支持注入推理函数以便无权重单元测试。
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.evidence.models import BoundingBox, DetBox
from app.vision.model_manager import ModelInsufficientVRAM, get_model_manager
from app.vision.vlm_client import VisionUnavailable

_MODEL: Any | None = None
_LOCK = threading.Lock()

TRAFFIC_CLASSES = {
    0: "机动车", 1: "大型客车", 2: "非机动车", 3: "行人", 4: "交通信号灯",
    5: "限速标志", 6: "禁令标志", 7: "指示标志", 8: "车道线", 9: "应急车道",
    10: "未戴头盔", 11: "遮挡号牌",
}


def weights_path() -> Path:
    env = (os.environ.get("TRAFFIC_YOLO_WEIGHTS") or "").strip()
    return Path(env) if env else Path("models/traffic_yolo/best.pt")


def nms(boxes: list[DetBox], iou_threshold: float = 0.45) -> list[DetBox]:
    """按置信度降序做类别感知 NMS，纯 Python 实现，结果可复现。"""
    ordered = sorted(boxes, key=lambda b: -b.conf)
    kept: list[DetBox] = []
    for box in ordered:
        if any(
            other.label == box.label and other.bbox.iou(box.bbox) > iou_threshold
            for other in kept
        ):
            continue
        kept.append(box)
    return kept


def _load_model(path: Path) -> Any:
    global _MODEL
    with _LOCK:
        if _MODEL is not None:
            return _MODEL
        if not path.is_file():
            raise VisionUnavailable(
                f"交通检测权重不存在：{path}；请先按 DATASET_CARD 训练或下载合规权重，系统不会伪造检测框"
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise VisionUnavailable("Ultralytics 未安装，无法执行交通目标检测") from exc
        try:
            get_model_manager().acquire("V", model_key="yolo:traffic", required_mb=600)
        except ModelInsufficientVRAM as exc:
            raise VisionUnavailable(str(exc)) from exc
        model = YOLO(str(path))
        _MODEL = model
        return model


class TrafficDetector:
    def __init__(
        self,
        model_path: Path | None = None,
        conf_threshold: float = 0.25,
        infer_fn: Callable[[Any], list[DetBox]] | None = None,
        model_version: str = "",
    ) -> None:
        self.model_path = model_path or weights_path()
        self.conf_threshold = conf_threshold
        self.infer_fn = infer_fn
        self.model_version = model_version or self.model_path.stem

    def status(self) -> dict[str, Any]:
        return {
            "available": self.infer_fn is not None or self.model_path.is_file(),
            "weights": str(self.model_path),
            "model_version": self.model_version,
            "classes": TRAFFIC_CLASSES,
        }

    def detect(self, image: Any, classes: list[str] | None = None, iou_threshold: float = 0.45) -> list[DetBox]:
        """输入图像路径 / ndarray / PIL，返回归一化 DetBox 列表。"""
        import cv2

        if isinstance(image, (str, Path)):
            arr = cv2.imdecode(np.fromfile(str(image), dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                raise VisionUnavailable("图像无法解码")
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        elif hasattr(image, "convert"):
            arr = np.asarray(image.convert("RGB"))
        else:
            arr = np.asarray(image)
        h, w = arr.shape[:2]
        if w <= 0 or h <= 0:
            return []
        if self.infer_fn is not None:
            raw = self.infer_fn(arr)
        else:
            model = _load_model(self.model_path)
            try:
                results = model.predict(arr, conf=self.conf_threshold, verbose=False)
            except Exception as exc:
                raise VisionUnavailable(f"YOLO 推理失败（{type(exc).__name__}）") from exc
            raw = []
            for res in results:
                for box in getattr(res, "boxes", []) or []:
                    xyxy = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    raw.append(DetBox(
                        label=TRAFFIC_CLASSES.get(cls_id, str(getattr(res, "names", {}).get(cls_id, f"class_{cls_id}"))),
                        conf=conf,
                        bbox=BoundingBox.from_pixels(xyxy[0], xyxy[1], xyxy[2], xyxy[3], w, h),
                        model_version=self.model_version,
                    ))
        filtered = [b for b in raw if b.conf >= self.conf_threshold and (not classes or b.label in classes)]
        return nms(filtered, iou_threshold)
