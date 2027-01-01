"""视频事件时间轴管道：场景切分 + 运动能量触发加密采样 + pHash 去重 + 事件合并。

修复固定均匀 4 帧漏检持续 <2s 瞬态事件的问题（计划书 M4 / D6）。
仅依赖已安装的 OpenCV，不引入 PySceneDetect / imagehash。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.evidence.models import VideoEvent


class VideoAnalysis(BaseModel):
    duration_s: float = 0.0
    fps: float = 0.0
    scene_count: int = 0
    sampled_timestamps: list[float] = Field(default_factory=list)
    dense_windows: list[list[float]] = Field(default_factory=list)
    dedup_dropped: int = 0
    events: list[VideoEvent] = Field(default_factory=list)
    warning: str = ""


def phash(frame_bgr: Any) -> int:
    """64 位感知哈希：32x32 灰度 DCT 低频 8x8 二值化。"""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if getattr(frame_bgr, "ndim", 2) == 3 else frame_bgr
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    med = float(np.median(dct[1:]))
    bits = (dct > med).flatten()
    return int(sum((1 << i) for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


def _decode_frames(video_path: Path, decode_fps: float = 4.0, max_frames: int = 1200) -> tuple[list[tuple[float, Any]], float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("视频无法解码")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = count / fps if fps > 0 and count > 0 else 0.0
    step = max(1, int(round(fps / decode_fps))) if fps > 0 else 1
    frames: list[tuple[float, Any]] = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx % step == 0:
            ts = idx / fps if fps > 0 else len(frames) / decode_fps
            frames.append((ts, frame))
        idx += 1
    cap.release()
    if not frames:
        raise ValueError("视频未解码出有效画面")
    return frames, fps or decode_fps, duration or (len(frames) / decode_fps)


def _signals(frames: list[tuple[float, Any]]) -> tuple[list[float], list[float]]:
    hist_diffs: list[float] = [0.0]
    motion: list[float] = [0.0]
    prev_gray = None
    prev_hist = None
    for _, frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([small], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is not None:
            hist_diffs.append(float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)))
        if prev_gray is not None:
            motion.append(float(np.mean(cv2.absdiff(small, prev_gray))))
        prev_gray, prev_hist = small, hist
    return hist_diffs, motion


def select_event_timestamps(
    frames: list[tuple[float, Any]],
    scene_threshold: float = 0.35,
    motion_threshold: float = 9.0,
    dense_half_window_s: float = 1.0,
    dense_step_s: float = 0.5,
    max_samples: int = 30,
) -> tuple[list[float], list[list[float]], int]:
    """三路融合选帧：场景切换 + 均匀兜底 + 运动突增局部加密。"""
    times = [t for t, _ in frames]
    duration = times[-1] - times[0]
    hist_diffs, motion = _signals(frames)
    scenes = [times[i] for i, d in enumerate(hist_diffs) if d > scene_threshold]
    spikes = [times[i] for i, m in enumerate(motion) if m > motion_threshold]
    uniform = [times[0] + duration * (i / 5.0) for i in range(6)] if duration > 0 else [times[0]]

    dense_windows: list[list[float]] = []
    merged: list[list[float]] = []
    for t in sorted(spikes):
        w = [max(times[0], t - dense_half_window_s), min(times[-1], t + dense_half_window_s)]
        if merged and w[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], w[1])
        else:
            merged.append(w)
    dense_windows = [[round(a, 2), round(b, 2)] for a, b in merged]
    dense: list[float] = []
    for a, b in merged:
        t = a
        while t <= b + 1e-6:
            dense.append(t)
            t += dense_step_s

    def snap(target: float) -> float:
        return min(times, key=lambda t: abs(t - target))

    candidates = sorted({round(snap(t), 3) for t in [*scenes, *uniform, *dense]})
    if len(candidates) > max_samples:
        # 优先保留场景切换与加密点，均匀兜底不足时按比例抽稀
        priority = {round(snap(t), 3) for t in [*scenes, *dense]}
        keep = sorted(t for t in candidates if t in priority)
        rest = [t for t in candidates if t not in priority]
        room = max_samples - len(keep)
        if room > 0:
            step = max(1, math.ceil(len(rest) / room))
            keep.extend(rest[::step][:room])
        candidates = sorted(keep)[:max_samples]
    return candidates, dense_windows, len(scenes)


def extract_video_events(
    video_path: str | Path,
    ocr_fn: Callable[[Any], str] | None = None,
    detect_fn: Callable[[Any], list[str]] | None = None,
    decode_fps: float = 4.0,
    max_samples: int = 30,
    phash_threshold: int = 6,
) -> VideoAnalysis:
    """解析视频时间轴并合并连续同类事件；ocr_fn/detect_fn 可注入以便无模型单测。"""
    frames, fps, duration = _decode_frames(Path(video_path), decode_fps=decode_fps)
    by_ts = {round(t, 3): frame for t, frame in frames}
    ts_list, dense_windows, scene_count = select_event_timestamps(frames, max_samples=max_samples)
    kept: list[tuple[float, Any]] = []
    seen_hashes: list[int] = []
    dropped = 0
    for t in ts_list:
        frame = by_ts.get(t)
        if frame is None:
            continue
        h = phash(frame)
        if any(hamming(h, old) <= phash_threshold for old in seen_hashes):
            dropped += 1
            continue
        seen_hashes.append(h)
        kept.append((t, frame))

    samples: list[tuple[float, str, list[str]]] = []
    for t, frame in kept:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        txt = (ocr_fn(rgb) or "").strip() if ocr_fn else ""
        labels = sorted(set(detect_fn(rgb) or [])) if detect_fn else []
        samples.append((t, txt, labels))

    events: list[VideoEvent] = []
    for t, txt, labels in samples:
        if events and events[-1].labels == labels and events[-1].ocr_text == txt and t - events[-1].end_s <= 1.2:
            events[-1].end_s = round(t, 2)
            events[-1].best_frame_s = round(t, 2)
        else:
            events.append(VideoEvent(
                start_s=round(t, 2), end_s=round(t, 2), labels=labels, ocr_text=txt,
                best_frame_s=round(t, 2), confidence=0.8 if (txt or labels) else 0.3,
            ))
    warning = "" if dense_windows else "未检测到明显运动突增，采用场景切分与均匀兜底采样"
    return VideoAnalysis(
        duration_s=round(duration, 2), fps=round(fps, 2), scene_count=scene_count,
        sampled_timestamps=[round(t, 2) for t in ts_list], dense_windows=dense_windows,
        dedup_dropped=dropped, events=events, warning=warning,
    )
