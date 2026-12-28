"""模型服务配置与连通性接口（本地大模型 / 云端 OpenAI 兼容 API 运行时切换）。

- GET  /api/llm/config：当前 provider、双档配置（密钥仅掩码）与连通性
- PUT  /api/llm/config：保存并切换到指定 provider（持久化到 data/runtime/llm_config.json）
- POST /api/llm/test  ：测试表单配置（不落盘、不切换）
"""
from __future__ import annotations

import hashlib
import threading
import time

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.generation.llm import LLMClient
from app.llm_config import LLMConfigError, apply_llm_config, get_state, merge_profile
from app.schemas import LLMConfigRequest

router = APIRouter(prefix="/api/llm", tags=["llm"])

PING_TTL_SEC = 15.0
PING_TIMEOUT_SEC = 20.0  # 覆盖本地模型冷启动首包
MAX_PING_CACHE_ENTRIES = 128
_PING_CACHE: dict[tuple[str, str, str], tuple[float, bool, str, float]] = {}
_PING_LOCK = threading.Lock()


def _cache_key(base_url: str, model: str, api_key: str) -> tuple[str, str, str]:
    digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12] if api_key else ""
    return (base_url, model, digest)


def probe_profile(
    base_url: str,
    model: str,
    api_key: str,
    *,
    timeout: float = PING_TIMEOUT_SEC,
    refresh: bool = False,
    use_cache: bool = True,
) -> dict:
    """探测某个 profile 的 LLM 可用性（带进程内 TTL 缓存）。"""
    key = _cache_key(base_url, model, api_key)
    now = time.time()
    if use_cache and not refresh:
        with _PING_LOCK:
            hit = _PING_CACHE.get(key)
        if hit and now - hit[0] < PING_TTL_SEC:
            return {"ok": hit[1], "detail": hit[2], "latency_ms": hit[3], "cached": True}
    if not api_key:
        res = {"ok": False, "detail": "未配置 API Key", "latency_ms": 0.0, "cached": False}
    elif not base_url or not model:
        res = {"ok": False, "detail": "base_url 或 model 未配置", "latency_ms": 0.0, "cached": False}
    else:
        t0 = time.perf_counter()
        ok, detail = LLMClient.ping_values(base_url, model, api_key, timeout=timeout)
        res = {
            "ok": ok,
            "detail": detail,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "cached": False,
        }
    with _PING_LOCK:
        if key in _PING_CACHE:
            del _PING_CACHE[key]
        elif len(_PING_CACHE) >= MAX_PING_CACHE_ENTRIES:
            # 淘汰最早插入的条目，避免长时间运行后探测缓存无上限增长
            _PING_CACHE.pop(next(iter(_PING_CACHE)))
        _PING_CACHE[key] = (now, res["ok"], res["detail"], res["latency_ms"])
    return res


def probe_active(settings=None, refresh: bool = False) -> dict:
    s = settings or get_settings()
    provider = s.llm_provider or "local"
    res = probe_profile(
        s.llm_base_url,
        s.llm_model,
        s.llm_api_key,
        refresh=refresh,
    )
    return {
        "provider": provider,
        "base_url": s.llm_base_url,
        "model": s.llm_model,
        **res,
    }


def invalidate_llm_caches() -> None:
    """模型服务切换后清理连通性缓存与判官证据缓存。"""
    with _PING_LOCK:
        _PING_CACHE.clear()
    from app.generation.judge import clear_judge_cache

    clear_judge_cache()


@router.get("/config")
def get_llm_config(refresh: int = 0) -> dict:
    s = get_settings()
    state = get_state(s)
    state["connection"] = probe_active(s, refresh=bool(refresh))
    return state


@router.put("/config")
def put_llm_config(req: LLMConfigRequest) -> dict:
    s = get_settings()
    try:
        apply_llm_config(
            s,
            req.provider,
            base_url=req.base_url,
            model=req.model,
            api_key=req.api_key,
        )
    except LLMConfigError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    invalidate_llm_caches()
    connection = probe_active(s, refresh=True)
    state = get_state(s)
    state["connection"] = connection
    label = "本地大模型" if req.provider == "local" else "云端 API"
    if connection["ok"]:
        message = f"已切换到{label}（{s.llm_model}），连接正常"
    else:
        can_fallback_local = (
            req.provider == "api"
            and s.llm_api_fallback_to_local
            and bool(s.local_llm_base_url and s.local_llm_model and s.local_llm_api_key)
        )
        tail = (
            "当前问答将尝试自动切回本地模型，本地也不可用则降级为检索片段"
            if can_fallback_local
            else "当前问答将降级为检索片段"
        )
        message = f"已保存并切换到{label}（{s.llm_model}），但连接检测未通过：{connection['detail']}；{tail}"
    return {"ok": True, "message": message, "config": state, "connection": connection}


@router.post("/test")
def test_llm_config(req: LLMConfigRequest) -> dict:
    s = get_settings()
    try:
        profile = merge_profile(
            s,
            req.provider,
            base_url=req.base_url,
            model=req.model,
            api_key=req.api_key,
            require_key=(req.provider == "api"),
        )
    except LLMConfigError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    res = probe_profile(
        profile["base_url"],
        profile["model"],
        profile["api_key"],
        refresh=True,
        use_cache=False,
    )
    return {
        "ok": res["ok"],
        "provider": req.provider,
        "base_url": profile["base_url"],
        "model": profile["model"],
        "detail": res["detail"],
        "latency_ms": res["latency_ms"],
    }
