"""本地安全卫生扫描：gitleaks / pip-audit（未安装时自动降级为内置明文密钥模式扫描）。

运行：D:/Anaconda3/python.exe scripts/security_scan.py [--json-out data/eval/security_scan_report.json]
报告只含文件名/行号/规则名，绝不回显命中的密钥内容。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SECRET_PATTERNS = [
    ("openai_sk", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\b(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{28,}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]

SKIP_DIRS = {"node_modules", ".git", "models", "huggingface_cache", "dist", "__pycache__", ".venv"}
SKIP_FILES = {"security_scan.py", ".env.example"}


def _tracked_files() -> list[Path]:
    try:
        out = subprocess.check_output(
            ["git", "ls-files"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL, timeout=30
        )
        return [ROOT / ln for ln in out.splitlines() if ln.strip()]
    except (OSError, subprocess.SubprocessError):
        return [p for p in ROOT.rglob("*") if p.is_file() and not (set(p.parts) & SKIP_DIRS)]


def _scan_text_files() -> list[dict]:
    findings: list[dict] = []
    files = [p for p in _tracked_files() if p.is_file() and p.name not in SKIP_FILES]
    # 单独加入本机 gitignored 运行配置，检测历史明文 API Key 落盘习惯
    runtime_cfg = ROOT / "data" / "runtime" / "llm_config.json"
    if runtime_cfg.is_file():
        files.append(runtime_cfg)
    for path in files:
        if any(part in SKIP_DIRS for part in path.parts) or path.suffix in {".png", ".jpg", ".pdf", ".gguf", ".zip", ".pyc"}:
            continue
        try:
            if path.stat().st_size > 1_000_000:
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        if rel.startswith("tests/"):
            # 测试夹具中的伪密钥不作为真实泄露告警
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append({"file": rel, "line": lineno, "rule": rule})
        if rel == "data/runtime/llm_config.json":
            try:
                data = json.loads(text)
                for name, prof in (data.get("profiles") or {}).items():
                    if isinstance(prof, dict):
                        key = str(prof.get("api_key") or "").strip()
                        env_key = "LOCAL_LLM_API_KEY" if name == "local" else "API_LLM_API_KEY"
                        if key and key != "ollama":
                            findings.append({"file": rel, "line": 0, "rule": f"plaintext_llm_key_{name}", "suggest_env": env_key})
            except ValueError:
                pass
    return findings


def _run_gitleaks() -> dict:
    exe = shutil.which("gitleaks")
    if not exe:
        return {"installed": False, "status": "skipped", "findings": _scan_text_files()}
    report = ROOT / "data" / "eval" / ".gitleaks_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [exe, "detect", "--source", str(ROOT), "--no-banner", "--report-format", "json", "--report-path", str(report)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        leaks = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else []
        if report.is_file():
            report.unlink(missing_ok=True)
        return {
            "installed": True,
            "status": "pass" if proc.returncode == 0 or not leaks else "fail",
            "exit_code": proc.returncode,
            "findings": [
                {"file": x.get("File", ""), "line": x.get("StartLine", 0), "rule": x.get("RuleID", "")}
                for x in (leaks or [])
            ],
        }
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return {"installed": True, "status": "error", "error": f"{type(e).__name__}: {e}", "findings": []}


def _run_pip_audit() -> dict:
    exe = shutil.which("pip-audit")
    if not exe:
        return {"installed": False, "status": "skipped", "note": "安装 pip-audit 后可启用依赖漏洞基线扫描"}
    try:
        proc = subprocess.run(
            [exe, "--format", "json"], cwd=ROOT, capture_output=True, text=True, timeout=240
        )
        data = json.loads(proc.stdout) if proc.stdout.strip().startswith("[") or proc.stdout.strip().startswith("{") else []
        vulns = data.get("dependencies", data) if isinstance(data, dict) else data
        return {
            "installed": True,
            "status": "pass" if proc.returncode == 0 else "fail",
            "exit_code": proc.returncode,
            "vulnerability_count": len(vulns or []),
        }
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return {"installed": True, "status": "error", "error": f"{type(e).__name__}: {e}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地密钥与依赖漏洞扫描")
    parser.add_argument("--json-out", default="data/eval/security_scan_report.json")
    args = parser.parse_args(argv)
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gitleaks": _run_gitleaks(),
        "pip_audit": _run_pip_audit(),
    }
    secret_count = len(report["gitleaks"]["findings"])
    report["secret_findings"] = secret_count
    out = ROOT / args.json_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"密钥命中：{secret_count}（报告：{out}）")
    print(f"pip-audit：{report['pip_audit']['status']}")
    for f in report["gitleaks"]["findings"][:20]:
        print(f"  - {f['file']}:{f['line']} [{f['rule']}]")
    return 1 if secret_count > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
