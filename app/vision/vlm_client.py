"""VisionLLMClient：本地 llama-server (VLM GGUF + mmproj) 与云端 OpenAI 兼容视觉 API 统一网关。

设计约束：
- 不引入 vLLM / 重量级依赖；Windows 上统一走 llama.cpp 的 OpenAI 兼容 /v1/chat/completions。
- 大图先按目标最长边缩放或按 ROI 裁剪，控制图像 token 预算，不盲目 tiling。
- 本地模型未配置或显存不足时明确报错/降级，绝不伪造视觉描述。
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from app.vision.model_manager import ModelInsufficientVRAM, get_model_manager

VisionBackend = Literal["local", "api"]
LOCAL_VLM_ENV = ("LOCAL_VLM_BASE_URL", "VLM_BASE_URL")
API_VLM_ENV = ("API_VLM_BASE_URL", "VISION_API_BASE_URL", "API_LLM_BASE_URL")
API_VLM_KEY_ENV = ("API_VLM_API_KEY", "VISION_API_KEY", "API_LLM_API_KEY", "DEEPSEEK_API_KEY")
DEFAULT_LOCAL_VLM_URL = "http://127.0.0.1:11435"


class ImageInput(BaseModel):
    """统一图像入参：文件路径、PIL 图像或 base64 字符串；detail 控制分辨率档位。"""

    path: str | None = None
    image: Any | None = Field(default=None, exclude=True)
    base64_data: str | None = None
    mime: str = "image/jpeg"
    detail: Literal["low", "high"] = "high"
    max_side: int = Field(default=1280, ge=256, le=4096)
    roi: list[float] | None = None  # 归一化 [x0,y0,x1,y1]，由检测框指导裁剪

    @classmethod
    def from_path(cls, path: str | Path, **kwargs: Any) -> "ImageInput":
        p = Path(path)
        return cls(path=str(p), mime=_mime_for(p.suffix), **kwargs)

    @classmethod
    def from_pil(cls, img: Any, **kwargs: Any) -> "ImageInput":
        return cls(image=img, **kwargs)


class VisionResult(BaseModel):
    text: str
    provider: VisionBackend
    model: str
    degraded: bool = False
    degraded_reason: str = ""
    latency_ms: float = 0.0
    image_tokens_est: int = 0
    raw: dict[str, Any] = Field(default_factory=dict)


class VisionUnavailable(Exception):
    """视觉后端不可用（未配置模型或显存不足），用于触发 OCR/检测文本降级。"""


def _mime_for(suffix: str) -> str:
    return {
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp", ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff",
    }.get((suffix or "").lower(), "image/jpeg")


def _env_first(names: tuple[str, ...]) -> str:
    for name in names:
        v = (os.environ.get(name) or "").strip()
        if v:
            return v
    return ""


def _encode_image(inp: ImageInput) -> tuple[str, int]:
    """编码为 data URI，返回 (data_uri, 估算图像 token 数)。"""
    if inp.base64_data:
        b64 = inp.base64_data
        side = 512 if inp.detail == "low" else 1024
    else:
        if inp.image is not None:
            img = inp.image.convert("RGB")
        elif inp.path:
            with Image.open(inp.path) as raw:
                img = raw.convert("RGB")
        else:
            raise VisionUnavailable("ImageInput 必须提供 path / image / base64_data 之一")
        w0, h0 = img.size
        if inp.roi and len(inp.roi) == 4:
            x0 = max(0, min(w0 - 1, int(inp.roi[0] * w0)))
            y0 = max(0, min(h0 - 1, int(inp.roi[1] * h0)))
            x1 = max(x0 + 1, min(w0, int(inp.roi[2] * w0)))
            y1 = max(y0 + 1, min(h0, int(inp.roi[3] * h0)))
            img = img.crop((x0, y0, x1, y1))
        max_side = 512 if inp.detail == "low" else inp.max_side
        scale = min(1.0, max_side / max(img.size))
        if scale < 1.0:
            img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    # llama.cpp/Qwen-VL 经验口径：低清约 256 token，高清按 28x28 patch 粗估
    tokens = 256 if inp.detail == "low" else max(256, min(2048, (len(b64) * 3 // 4) // 96))
    return f"data:image/jpeg;base64,{b64}", tokens


class VisionLLMClient:
    def __init__(
        self,
        backend: VisionBackend | None = None,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        timeout_s: float = 90.0,
    ) -> None:
        self.backend: VisionBackend = backend or ("api" if _env_first(API_VLM_ENV) else "local")
        self.base_url = base_url or _env_first(LOCAL_VLM_ENV if self.backend == "local" else API_VLM_ENV)
        if self.backend == "local" and not self.base_url:
            self.base_url = DEFAULT_LOCAL_VLM_URL
        self.model = model or os.environ.get("LOCAL_VLM_MODEL", "qwen2.5-vl-3b-instruct")
        self.api_key = api_key or _env_first(API_VLM_KEY_ENV)
        self.timeout_s = timeout_s

    def is_configured(self) -> bool:
        return bool(self.base_url)

    def inspect_images(
        self,
        images: list[ImageInput],
        prompt: str,
        response_schema: dict[str, Any] | None = None,
        max_tokens: int = 512,
    ) -> VisionResult:
        if not images:
            raise VisionUnavailable("未提供任何图像")
        t0 = time.perf_counter()
        mgr = get_model_manager()
        try:
            mgr.acquire("V" if self.backend == "local" else "C", model_key=f"vlm:{self.backend}:{self.model}")
        except ModelInsufficientVRAM as exc:
            raise VisionUnavailable(str(exc)) from exc

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        est_tokens = 0
        for inp in images[:4]:
            uri, tokens = _encode_image(inp)
            est_tokens += tokens
            content.append({"type": "image_url", "image_url": {"url": uri, "detail": inp.detail}})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if response_schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "vision_result", "schema": response_schema}}
        headers = {"Content-Type": "application/json"}
        if self.backend == "api" and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.base_url.rstrip("/") + "/v1/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                body = resp.json()
            text = (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            return VisionResult(
                text=str(text), provider=self.backend, model=self.model,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                image_tokens_est=est_tokens, raw={"usage": body.get("usage") or {}},
            )
        except Exception as exc:
            raise VisionUnavailable(f"视觉模型调用失败（{type(exc).__name__}）") from exc
        finally:
            with mgr._lock:
                mgr._loaded.discard(f"vlm:{self.backend}:{self.model}")
