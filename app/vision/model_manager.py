"""显存互斥调度器（计划书 M8，4060 8GB 硬约束）。

核心铁律：加载任何本地大模型前必须检查整机剩余显存 ≥ 需求 + 1 GiB 安全水位；
不足则直接拒绝，绝不触发 OOM 波及其他进程（如用户的后台训练任务）。
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Literal

RunMode = Literal["T", "V", "C"]

SAFETY_MB = 1024
MODE_REQUIREMENTS_MB: dict[RunMode, int] = {
    "T": 5200,   # bge + reranker + 9B Q4
    "V": 4500,   # YOLO 小模型 + 3B VLM Q4 + mmproj
    "C": 1500,   # 仅本地 OCR/检测/向量，VLM 走云端
}


def gpu_memory_mb() -> dict[str, int]:
    """返回整机显存 used/free/total（MiB）；无 GPU 时返回 0。"""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total = int(info.total // (1024 * 1024))
        used = int(info.used // (1024 * 1024))
        return {"total": total, "used": used, "free": max(0, total - used)}
    except Exception:
        return {"total": 0, "used": 0, "free": 0}


class ModelInsufficientVRAM(Exception):
    """显存余量不足，加载被前置拦截（非基础设施崩溃，调用方应降级）。"""

    def __init__(self, required_mb: int, free_mb: int, safety_mb: int = SAFETY_MB) -> None:
        self.required_mb = required_mb
        self.free_mb = free_mb
        self.safety_mb = safety_mb
        super().__init__(
            f"显存不足：需要 {required_mb + safety_mb} MiB（含 {safety_mb} MiB 安全水位），"
            f"当前仅剩 {free_mb} MiB；已拒绝加载本地模型以保护其他 GPU 进程"
        )


class ModelManager:
    """全局互斥模型状态机：Mode T（文本）/ Mode V（本地视觉）/ Mode C（云端协同）。"""

    def __init__(self, safety_mb: int = SAFETY_MB) -> None:
        self._lock = threading.RLock()
        self._active_mode: RunMode = "T"
        self._loaded: set[str] = set()
        self._safety_mb = safety_mb
        self._switch_history: list[dict[str, Any]] = []

    @property
    def active_mode(self) -> RunMode:
        return self._active_mode

    def check_headroom(self, required_mb: int, safety_mb: int | None = None) -> dict[str, Any]:
        margin = self._safety_mb if safety_mb is None else safety_mb
        mem = gpu_memory_mb()
        need = required_mb + margin
        ok = mem["total"] > 0 and mem["free"] >= need
        return {"ok": ok, "required_mb": need, "safety_mb": margin, **mem}

    def acquire(self, mode: RunMode, model_key: str = "", required_mb: int | None = None) -> dict[str, Any]:
        """申请进入运行模式并加载模型；互斥锁保证不会并发拉起两个大模型实例。"""
        need = MODE_REQUIREMENTS_MB[mode] if required_mb is None else required_mb
        with self._lock:
            check = self.check_headroom(need)
            if not check["ok"]:
                raise ModelInsufficientVRAM(need, check["free"], check["safety_mb"])
            t0 = time.perf_counter()
            switched_from = self._active_mode
            if model_key:
                self._loaded.add(model_key)
            self._active_mode = mode
            rec = {
                "from": switched_from,
                "to": mode,
                "model": model_key,
                "switch_ms": round((time.perf_counter() - t0) * 1000, 2),
                "gpu_free_mb": check["free"],
            }
            self._switch_history.append(rec)
            return rec

    @contextmanager
    def exclusive(self, mode: RunMode, model_key: str = "", required_mb: int | None = None) -> Iterator[dict[str, Any]]:
        rec = self.acquire(mode, model_key, required_mb)
        try:
            yield rec
        finally:
            with self._lock:
                if model_key:
                    self._loaded.discard(model_key)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_mode": self._active_mode,
                "loaded": sorted(self._loaded),
                "gpu": gpu_memory_mb(),
                "safety_mb": self._safety_mb,
                "switch_count": len(self._switch_history),
                "last_switch": self._switch_history[-1] if self._switch_history else None,
            }


_MANAGER: ModelManager | None = None
_MANAGER_LOCK = threading.Lock()


def get_model_manager() -> ModelManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = ModelManager()
        return _MANAGER
