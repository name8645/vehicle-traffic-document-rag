"""音频 ASR 管道：faster-whisper CPU int8 + VAD，带时间戳，不占 4060 显存。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.vision.vlm_client import VisionUnavailable


class AsrSegment(BaseModel):
    start_s: float
    end_s: float
    text: str
    language: str = "zh"


class AsrResult(BaseModel):
    segments: list[AsrSegment]
    language: str = "zh"
    model: str = ""
    device: str = "cpu"
    compute_type: str = "int8"


def transcribe_audio(
    audio_path: str | Path,
    language: str = "zh",
    model_size: str | None = None,
    cpu_threads: int = 4,
) -> AsrResult:
    size = model_size or os.environ.get("ATTACHMENT_WHISPER_MODEL", "base")
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise VisionUnavailable(
            "faster-whisper 未安装，无法转写音频；系统不会伪造语音内容，仅保留音频元数据"
        ) from exc
    p = Path(audio_path)
    if not p.is_file():
        raise VisionUnavailable("音频文件不存在")
    try:
        model = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=cpu_threads)
        segments_iter, info = model.transcribe(str(p), language=language, vad_filter=True)
        segs = [
            AsrSegment(start_s=round(float(s.start), 2), end_s=round(float(s.end), 2),
                       text=(s.text or "").strip(), language=getattr(info, "language", language) or language)
            for s in segments_iter
            if (s.text or "").strip()
        ]
        return AsrResult(segments=segs, language=getattr(info, "language", language) or language,
                         model=size, device="cpu", compute_type="int8")
    except Exception as exc:
        raise VisionUnavailable(f"音频转写失败（{type(exc).__name__}）") from exc
