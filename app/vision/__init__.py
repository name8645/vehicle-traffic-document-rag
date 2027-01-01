"""视觉理解层：VLM 网关、OCR 版面、专用检测、视频事件与显存调度。"""
from app.vision.model_manager import ModelManager, get_model_manager

__all__ = ["ModelManager", "get_model_manager"]
