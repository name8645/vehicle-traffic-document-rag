"""MS0 阶段 0 回归：密钥环境变量优先、明文迁移与安全扫描。"""
from __future__ import annotations

import json

from app.config import get_settings
from app import llm_config
import scripts.security_scan as security_scan


def _settings_copy(tmp_path):
    s = get_settings().model_copy(deep=True)
    s.llm_config_path = tmp_path / "llm_config.json"
    return s


def test_env_key_overrides_config_file_and_is_not_persisted(tmp_path, monkeypatch):
    cfg = tmp_path / "llm_config.json"
    cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "provider": "api",
                "profiles": {
                    "local": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen3.5-9b", "api_key": "ollama"},
                    "api": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-flash", "api_key": "file-secret-1234567890"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    s = _settings_copy(tmp_path)
    monkeypatch.setattr(llm_config, "_env_secret", lambda names: "env-secret-abcdefghijkl" if "API_LLM_API_KEY" in names else "")
    llm_config.initialize_llm_settings(s)
    assert s.api_llm_api_key == "env-secret-abcdefghijkl"
    assert llm_config.get_state(s)["key_source"]["api"] == "env"
    assert "env-secret" not in llm_config.get_state(s)["profiles"]["api"]["key_masked"]

    llm_config.apply_llm_config(s, "api", model="deepseek-chat")
    saved = json.loads(cfg.read_text(encoding="utf-8"))
    assert saved["profiles"]["api"]["api_key"] == ""
    assert "env-secret-abcdefghijkl" not in cfg.read_text(encoding="utf-8")
    assert saved["profiles"]["api"]["model"] == "deepseek-chat"


def test_apply_llm_config_persists_explicit_key_when_no_env(tmp_path, monkeypatch):
    s = _settings_copy(tmp_path)
    monkeypatch.setattr(llm_config, "_env_secret", lambda names: "")
    llm_config.initialize_llm_settings(s)
    llm_config.apply_llm_config(
        s, "api", base_url="https://api.example.com/v1", model="demo", api_key="explicit-key-1234567890"
    )
    saved = json.loads((tmp_path / "llm_config.json").read_text(encoding="utf-8"))
    assert saved["profiles"]["api"]["api_key"] == "explicit-key-1234567890"


def test_migrate_keys_to_env_idempotent(tmp_path, monkeypatch):
    import scripts.migrate_keys_to_env as migrator

    cfg = tmp_path / "llm_config.json"
    env = tmp_path / ".env"
    cfg.write_text(
        json.dumps(
            {
                "version": 1,
                "provider": "api",
                "profiles": {
                    "local": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen3.5-9b", "api_key": "ollama"},
                    "api": {"base_url": "https://api.deepseek.com/v1", "model": "deepseek-flash", "api_key": "sk-migration-secret-1234567890"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(migrator, "CONFIG_PATH", cfg)
    monkeypatch.setattr(migrator, "ENV_PATH", env)
    assert migrator.main() == 0
    assert env.read_text(encoding="utf-8").count("API_LLM_API_KEY=") == 1
    assert "sk-migration-secret-1234567890" in env.read_text(encoding="utf-8")
    assert json.loads(cfg.read_text(encoding="utf-8"))["profiles"]["api"]["api_key"] == ""
    assert migrator.main() == 0
    assert env.read_text(encoding="utf-8").count("API_LLM_API_KEY=") == 1


def test_security_scan_flags_plaintext_key_without_echoing_secret(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "data" / "runtime" / "llm_config.json"
    cfg.parent.mkdir(parents=True)
    fake_key = "sk-scan-secret-0123456789abcdef"
    cfg.write_text(
        json.dumps(
            {
                "provider": "api",
                "profiles": {
                    "api": {
                        "base_url": "https://api.deepseek.com/v1",
                        "model": "deepseek-flash",
                        "api_key": fake_key,
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(security_scan, "ROOT", tmp_path)
    monkeypatch.setattr(security_scan.shutil, "which", lambda name: None)
    out = tmp_path / "report.json"
    assert security_scan.main(["--json-out", str(out)]) == 1
    raw = out.read_text(encoding="utf-8")
    assert "plaintext_llm_key_api" in raw
    assert fake_key not in raw
    assert fake_key not in capsys.readouterr().out

    cfg.write_text(json.dumps({"provider": "local", "profiles": {"api": {"api_key": ""}}}, ensure_ascii=False), encoding="utf-8")
    assert security_scan.main(["--json-out", str(out)]) == 0


def test_get_state_masks_key():
    state = llm_config.get_state(get_settings())
    for name, prof in state["profiles"].items():
        key = getattr(get_settings(), f"{name}_llm_api_key")
        if key and key != "ollama":
            assert key not in prof["key_masked"]
            assert "*" in prof["key_masked"]
