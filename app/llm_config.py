"""本地大模型 / 云端 OpenAI 兼容 API 的运行时配置与切换。

配置来源优先级：
1. `data/runtime/llm_config.json`（前端「模型服务」面板保存，含两个 profile，Git 忽略）；
2. 环境变量 / `.env`：`API_LLM_API_KEY`、`DEEPSEEK_API_KEY`、`LOCAL_LLM_API_KEY`（优先级高于落盘配置文件）；
   `LOCAL_LLM_*` / `API_LLM_*` / `LLM_PROVIDER`；
3. 兼容旧版 `.env` 的 `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`（按 URL 是否本机地址归入 local 或 api）。

生效字段仍是 `settings.llm_base_url / llm_model / llm_api_key / llm_provider`，
因此 LLMClient、判官、评测脚本无需改调用口径即可自动跟随当前 provider。
密钥优先从环境变量/本机 gitignored `.env` 读取；运行配置文件不落盘来自环境变量的密钥，接口仅返回掩码。
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

LOCAL_DEFAULT_BASE_URL = "http://localhost:11434/v1"
LOCAL_DEFAULT_MODEL = "qwen3.5-9b"
LOCAL_DEFAULT_API_KEY = "ollama"
API_DEFAULT_BASE_URL = "https://api.openai.com/v1"
API_DEFAULT_MODEL = "gpt-4o-mini"
API_DEFAULT_API_KEY = ""

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}
_CONFIG_LOCK = threading.RLock()
ENV_API_KEY_VARS = ("API_LLM_API_KEY", "DEEPSEEK_API_KEY", "LLM_API_KEY")
ENV_LOCAL_KEY_VARS = ("LOCAL_LLM_API_KEY",)
_KEY_SOURCE: dict[str, str] = {"local": "default", "api": "none"}


class LLMConfigError(ValueError):
    """模型服务配置非法（由接口层转为 422）。"""


def is_local_url(url: str | None) -> bool:
    if not url:
        return False
    try:
        host = (urlparse(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host in _LOCAL_HOSTS or host.startswith("127.")


def mask_key(key: str | None) -> str:
    if not key:
        return ""
    if len(key) <= 4:
        return "****"
    if len(key) <= 8:
        return f"{key[:1]}****{key[-1:]}"
    return f"{key[:3]}****{key[-2:]}"


def _clean(v: str | None) -> str:
    return (v or "").strip()


def _read_dotenv(names: tuple[str, ...]) -> str:
    """读取 gitignored .env 中的密钥（不修改 os.environ，兼容 pydantic-settings 的加载口径）。"""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return ""
    try:
        values: dict[str, str] = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            values[k.strip()] = _clean(v).strip("\"'")
    except OSError:
        return ""
    for name in names:
        if values.get(name):
            return values[name]
    return ""


def _env_secret(names: tuple[str, ...]) -> str:
    for name in names:
        val = _clean(os.environ.get(name))
        if val:
            return val
    return _read_dotenv(names)


def _default_profiles(settings) -> dict[str, dict[str, str]]:
    legacy_local = is_local_url(getattr(settings, "llm_base_url", ""))
    local_base = _clean(getattr(settings, "local_llm_base_url", "")) or (
        _clean(settings.llm_base_url) if legacy_local else ""
    ) or LOCAL_DEFAULT_BASE_URL
    local_model = _clean(getattr(settings, "local_llm_model", "")) or (
        _clean(settings.llm_model) if legacy_local else ""
    ) or LOCAL_DEFAULT_MODEL
    local_key = _clean(getattr(settings, "local_llm_api_key", "")) or (
        _clean(settings.llm_api_key) if legacy_local else ""
    ) or LOCAL_DEFAULT_API_KEY
    api_base = _clean(getattr(settings, "api_llm_base_url", "")) or (
        _clean(settings.llm_base_url) if not legacy_local else ""
    ) or API_DEFAULT_BASE_URL
    api_model = _clean(getattr(settings, "api_llm_model", "")) or (
        _clean(settings.llm_model) if not legacy_local else ""
    ) or API_DEFAULT_MODEL
    api_key = _clean(getattr(settings, "api_llm_api_key", "")) or (
        _clean(settings.llm_api_key) if not legacy_local else ""
    ) or API_DEFAULT_API_KEY
    return {
        "local": {
            "base_url": local_base.rstrip("/"),
            "model": local_model,
            "api_key": local_key,
        },
        "api": {
            "base_url": api_base.rstrip("/"),
            "model": api_model,
            "api_key": api_key,
        },
    }


def _write_profiles(settings, profiles: dict[str, dict[str, str]]) -> None:
    for name in ("local", "api"):
        for key in ("base_url", "model", "api_key"):
            setattr(settings, f"{name}_llm_{key}", profiles[name][key])


def _activate(settings, profile: dict[str, str], provider: str) -> None:
    settings.llm_provider = provider
    settings.llm_base_url = profile["base_url"]
    settings.llm_model = profile["model"]
    settings.llm_api_key = profile["api_key"]


def initialize_llm_settings(settings) -> None:
    """读取运行配置与环境变量，初始化双档配置并激活当前 provider（仅 get_settings 初始化时调用）。

    密钥优先级：环境变量 / gitignored `.env` > 运行配置文件 > 内置默认值。
    """
    global _KEY_SOURCE
    with _CONFIG_LOCK:
        profiles = _default_profiles(settings)
        _KEY_SOURCE = {"local": "default", "api": "none"}
        provider = _clean(getattr(settings, "llm_provider", "")).lower()
        if provider not in ("local", "api"):
            provider = "local" if is_local_url(getattr(settings, "llm_base_url", "")) else "api"
        cfg_path = Path(settings.llm_config_path)
        if cfg_path.exists():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("运行配置根节点必须是对象")
                if data.get("provider") in ("local", "api"):
                    provider = data["provider"]
                saved_profiles = data.get("profiles")
                if not isinstance(saved_profiles, dict):
                    saved_profiles = {}
                for name in ("local", "api"):
                    saved = saved_profiles.get(name)
                    if not isinstance(saved, dict):
                        continue
                    for key in ("base_url", "model", "api_key"):
                        val = _clean(str(saved.get(key) or ""))
                        if key == "base_url":
                            val = val.rstrip("/")
                        if val:
                            profiles[name][key] = val
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        for name, var_names in (("local", ENV_LOCAL_KEY_VARS), ("api", ENV_API_KEY_VARS)):
            env_key = _env_secret(var_names)
            if env_key:
                profiles[name]["api_key"] = env_key
                _KEY_SOURCE[name] = "env"
            elif profiles[name]["api_key"] and _KEY_SOURCE[name] == "none":
                _KEY_SOURCE[name] = "file"
        _write_profiles(settings, profiles)
        _activate(settings, profiles[provider], provider)


def get_state(settings) -> dict[str, Any]:
    profiles: dict[str, dict[str, Any]] = {}
    labels = {"local": "本地大模型（llama-server / Ollama 等）", "api": "云端 API（OpenAI 兼容）"}
    for name in ("local", "api"):
        base = getattr(settings, f"{name}_llm_base_url")
        model = getattr(settings, f"{name}_llm_model")
        key = getattr(settings, f"{name}_llm_api_key")
        profiles[name] = {
            "label": labels[name],
            "base_url": base,
            "model": model,
            "has_key": bool(key),
            "key_masked": mask_key(key),
            "configured": bool(base and model and key),
        }
    active = getattr(settings, "llm_provider", "") or (
        "local" if is_local_url(settings.llm_base_url) else "api"
    )
    if active not in profiles:
        active = "local"
    return {
        "provider": active,
        "active": {
            "provider": active,
            "base_url": profiles[active]["base_url"],
            "model": profiles[active]["model"],
            "has_key": profiles[active]["has_key"],
            "key_masked": profiles[active]["key_masked"],
        },
        "profiles": profiles,
        "judge_enabled": bool(getattr(settings, "llm_judge_enabled", True)),
        "faithfulness_enabled": bool(getattr(settings, "llm_faithfulness_enabled", True)),
        "timeout": float(getattr(settings, "llm_timeout", 120.0)),
        "persisted": Path(settings.llm_config_path).exists(),
        "key_source": dict(_KEY_SOURCE),
    }


def merge_profile(
    settings,
    provider: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    require_key: bool = True,
) -> dict[str, str]:
    """合并请求字段与已保存 profile，校验必填项；api_key 为 None/空/掩码值时沿用已保存密钥。"""
    if provider not in ("local", "api"):
        raise LLMConfigError(f"未知 provider：{provider}")
    current = {
        "base_url": getattr(settings, f"{provider}_llm_base_url"),
        "model": getattr(settings, f"{provider}_llm_model"),
        "api_key": getattr(settings, f"{provider}_llm_api_key"),
    }
    profile = dict(current)
    if base_url is not None:
        profile["base_url"] = base_url.strip().rstrip("/")
    if model is not None:
        profile["model"] = model.strip()
    if api_key:
        key = api_key.strip()
        if "*" not in key:
            profile["api_key"] = key
    if not profile["base_url"]:
        raise LLMConfigError("base_url 不能为空")
    if not profile["base_url"].startswith(("http://", "https://")):
        raise LLMConfigError("base_url 必须以 http:// 或 https:// 开头")
    if not profile["model"]:
        raise LLMConfigError("model 不能为空")
    if provider == "local" and not profile["api_key"]:
        profile["api_key"] = LOCAL_DEFAULT_API_KEY
    if require_key and provider == "api" and not profile["api_key"]:
        raise LLMConfigError("API 模式需要填写 API Key")
    return profile


def apply_llm_config(
    settings,
    provider: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """切换 provider 并持久化双档配置到 data/runtime/llm_config.json（原子写）。"""
    if provider not in ("local", "api"):
        raise LLMConfigError(f"未知 provider：{provider}")
    with _CONFIG_LOCK:
        profiles = {
            "local": {
                "base_url": settings.local_llm_base_url,
                "model": settings.local_llm_model,
                "api_key": settings.local_llm_api_key,
            },
            "api": {
                "base_url": settings.api_llm_base_url,
                "model": settings.api_llm_model,
                "api_key": settings.api_llm_api_key,
            },
        }
        profiles[provider] = merge_profile(
            settings, provider, base_url=base_url, model=model, api_key=api_key
        )
        # 来自环境变量 / .env 的密钥不落盘，配置文件只保存 base_url、model 与 provider
        persisted_profiles = {
            name: {
                **prof,
                "api_key": "" if _KEY_SOURCE.get(name) == "env" else prof["api_key"],
            }
            for name, prof in profiles.items()
        }
        payload = {"version": 1, "provider": provider, "profiles": persisted_profiles}
        path = Path(settings.llm_config_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, path)
        except OSError as e:
            raise LLMConfigError(f"配置写入失败：{type(e).__name__}: {e}") from e
        _write_profiles(settings, profiles)
        _activate(settings, profiles[provider], provider)
        return get_state(settings)
