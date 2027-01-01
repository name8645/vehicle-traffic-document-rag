"""把 data/runtime/llm_config.json 中的明文密钥迁移到 gitignored .env。

运行：D:/Anaconda3/python.exe scripts/migrate_keys_to_env.py
幂等：已迁移的 profile（api_key 为空）不重复写 .env；不打印任何密钥内容。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "data" / "runtime" / "llm_config.json"
ENV_PATH = ROOT / ".env"
ENV_VAR_FOR = {"api": "API_LLM_API_KEY", "local": "LOCAL_LLM_API_KEY"}
DEFAULT_LOCAL_KEY = "ollama"


def _load_env_lines() -> list[str]:
    if not ENV_PATH.is_file():
        return []
    return ENV_PATH.read_text(encoding="utf-8").splitlines()


def _upsert_env(lines: list[str], var: str, value: str) -> list[str]:
    prefix = var + "="
    out = [ln for ln in lines if not ln.strip().startswith(prefix)]
    out.append(f"{prefix}{value}")
    return out


def main() -> int:
    if not CONFIG_PATH.is_file():
        print("llm_config.json 不存在，无需迁移")
        return 0
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        print("配置缺少 profiles，无需迁移")
        return 0

    env_lines = _load_env_lines()
    migrated: list[str] = []
    for name in ("api", "local"):
        prof = profiles.get(name)
        if not isinstance(prof, dict):
            continue
        key = str(prof.get("api_key") or "").strip()
        if not key or (name == "local" and key == DEFAULT_LOCAL_KEY):
            continue
        var = ENV_VAR_FOR[name]
        env_lines = _upsert_env(env_lines, var, key)
        prof["api_key"] = ""
        migrated.append(f"{name} -> {var}（{len(key)} 字符）")

    if not migrated:
        print("运行配置中无待迁移的明文密钥")
        return 0
    ENV_PATH.write_text("\n".join(env_lines).rstrip() + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_PATH, 0o600)
    except OSError:
        pass
    tmp = CONFIG_PATH.with_suffix(CONFIG_PATH.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, CONFIG_PATH)
    try:
        os.chmod(CONFIG_PATH, 0o600)
    except OSError:
        pass
    print("已迁移：" + "；".join(migrated))
    try:
        env_label = str(ENV_PATH.relative_to(ROOT))
    except ValueError:
        env_label = str(ENV_PATH)
    print(f"密钥仅保存在 {env_label}（已在 .gitignore 中忽略），重启服务后自动生效")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
