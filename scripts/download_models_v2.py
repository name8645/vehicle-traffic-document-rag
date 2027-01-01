# -*- coding: utf-8 -*-
"""模型资产清单与完整性校验（MS5：模型资产可复现，大权重不入 Git）。

功能：
- `--status`（默认）：列出各模型资产用途、本地状态、期望文件与 SHA256 校验结果；
- `--record-sha`：为本地已存在文件记录实际 SHA256 到 data/models_manifest_v2.json；
- `--only <name>`：按清单从 ModelScope 下载缺失文件（校验记录值；未记录则下载后记录）；
- `--json-out`：输出机器可读报告（默认 data/eval/models_status_report.json）。

说明：VLM（Qwen2.5-VL GGUF + mmproj）与 ASR（faster-whisper）权重体积大、许可证各异，
仓库只放清单与脚本，不提交权重；未下载时状态为 missing，不影响文本主链路启动。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "models_manifest_v2.json"

# 本地已有资产：文件清单固定，SHA256 由 --record-sha 记录本机实测基线
# 可选资产：仅声明仓库与用途，不伪造文件清单，按仓库列出的文件下载
DEFAULT_ASSETS: list[dict[str, Any]] = [
    {
        "name": "bge-small-zh-v1.5",
        "role": "文本向量编码（embedding）",
        "license": "MIT（BAAI/bge-small-zh-v1.5）",
        "required": True,
        "local_dir": "models/bge-small-zh-v1.5",
        "source": {"type": "modelscope", "repo": "BAAI/bge-small-zh-v1.5", "file": "model.safetensors"},
        "files": [
            "config.json", "config_sentence_transformers.json", "model.safetensors", "modules.json",
            "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
            "tokenizer_config.json", "vocab.txt",
        ],
        "sha256": {},
    },
    {
        "name": "bge-reranker-base",
        "role": "重排（rerank）",
        "license": "MIT（BAAI/bge-reranker-base）",
        "required": True,
        "local_dir": "models/bge-reranker-base",
        "source": {"type": "hf-mirror", "repo": "BAAI/bge-reranker-base", "file": "model.safetensors"},
        "files": [
            "config.json", "model.safetensors", "sentencepiece.bpe.model",
            "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
        ],
        "sha256": {},
    },
    {
        "name": "mmarco-mMiniLMv2-L12-H384-v1",
        "role": "轻量重排备选（CPU/ONNX）",
        "license": "Apache-2.0（cross-encoder/mmarco-mMiniLMv2-L12-H384-v1）",
        "required": False,
        "local_dir": "models/mmarco-mMiniLMv2-L12-H384-v1",
        "source": {"type": "hf-mirror", "repo": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "file": "onnx/model_quantized.onnx"},
        "files": [
            "config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
            "tokenizer.json", "tokenizer_config.json", "onnx/model_quantized.onnx",
        ],
        "sha256": {},
    },
    {
        "name": "qwen2.5-vl-3b-gguf",
        "role": "本地视觉语言模型（Mode V，需 mmproj）",
        "license": "Apache-2.0（Qwen/Qwen2.5-VL-3B-Instruct）",
        "required": False,
        "local_dir": "models/qwen2.5-vl-3b",
        "source": {"type": "modelscope", "repo": "Qwen/Qwen2.5-VL-3B-Instruct-GGUF", "file": ""},
        "discover": True,
        "extensions": [".gguf"],
        "sha256": {},
        "note": "仓库文件名为候选，下载前先 --status 查看；若仓库无 GGUF 请从官方/可信镜像获取后放入 local_dir 并 --record-sha",
    },
    {
        "name": "faster-whisper-base",
        "role": "音频转写（CPU int8 ASR）",
        "license": "MIT（Systran/faster-whisper-base）",
        "required": False,
        "local_dir": "models/faster-whisper-base",
        "source": {"type": "hf-mirror", "repo": "Systran/faster-whisper-base", "file": "model.bin"},
        "discover": True,
        "extensions": [".bin", ".json", ".txt"],
        "sha256": {},
        "note": "下载后设置 ATTACHMENT_WHISPER_MODEL 指向本地目录或模型名",
    },
    {
        "name": "traffic-yolo",
        "role": "交通目标/标志/车牌检测权重（app/vision/detector.py）",
        "license": "待补（自训权重，训练数据与超参见 MODEL_CARD.md）",
        "required": False,
        "local_dir": "models/traffic_yolo",
        "source": {"type": "local-trained", "repo": "", "file": "best.pt"},
        "files": ["best.pt"],
        "sha256": {},
        "note": "当前尚未提供权重；缺失时检测工具明确返回不可用，不伪造检测框",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"version": 2, "assets": DEFAULT_ASSETS}


def save_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _asset_files(asset: dict[str, Any], local_dir: Path) -> list[str]:
    if asset.get("files"):
        return list(asset["files"])
    if local_dir.is_dir():
        return sorted(str(p.relative_to(local_dir)) for p in local_dir.rglob("*") if p.is_file())
    return []


def check_asset(asset: dict[str, Any], compute_missing_hash: bool = False) -> dict[str, Any]:
    local_dir = ROOT / asset["local_dir"]
    expected = dict(asset.get("sha256") or {})
    files = _asset_files(asset, local_dir)
    if asset.get("discover") and not files:
        files = list(expected.keys())
    present, missing, mismatched, unhashed = [], [], [], []
    for rel in files:
        p = local_dir / rel
        if not p.is_file():
            missing.append(rel)
            continue
        present.append(rel)
        want = expected.get(rel)
        if want:
            got = sha256_file(p)
            if got != want:
                mismatched.append({"file": rel, "expected": want, "actual": got})
        else:
            unhashed.append(rel)
            if compute_missing_hash:
                expected[rel] = sha256_file(p)
    if all(f in present for f in files) and files and not mismatched:
        status = "ok"
    elif present:
        status = "partial"
    else:
        status = "missing"
    notes = []
    if asset.get("required") is False and status == "missing":
        notes.append("可选资产，缺失不影响文本主链路")
    if asset.get("source", {}).get("type") == "local-trained":
        notes.append("自训权重未提供，缺失时相关工具明确不可用")
    return {
        "name": asset["name"],
        "role": asset["role"],
        "license": asset["license"],
        "required": bool(asset.get("required")),
        "local_dir": asset["local_dir"],
        "status": status,
        "files_present": len(present),
        "files_expected": len(files),
        "missing_files": missing[:8],
        "mismatched": mismatched,
        "unhashed_count": len(unhashed),
        "notes": notes,
    }


def _download_modelscope(repo: str, out_dir: Path, only_file: str = "", extensions: list[str] | None = None) -> list[str]:
    list_url = (
        "https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Root=".format(
            repo=urllib.parse.quote(repo, safe="/")
        )
    )
    with urllib.request.urlopen(list_url, timeout=30) as resp:
        listing = json.loads(resp.read().decode("utf-8"))
    files = []
    for item in listing.get("Data", {}).get("Files", []):
        path = item.get("Path") or ""
        if item.get("Type") == "tree":
            continue
        if only_file and path != only_file:
            continue
        if extensions and not any(path.endswith(ext) for ext in extensions):
            continue
        files.append((path, item.get("Size") or 0))
    downloaded: list[str] = []
    for path, _size in files:
        target = out_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size > 0:
            downloaded.append(path)
            continue
        url = "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={path}".format(
            repo=urllib.parse.quote(repo, safe="/"), path=urllib.parse.quote(path, safe="")
        )
        print(f"[download] {path} ...", flush=True)
        with urllib.request.urlopen(url, timeout=120) as resp:
            target.write_bytes(resp.read())
        downloaded.append(path)
    return downloaded


def main() -> int:
    ap = argparse.ArgumentParser(description="模型资产清单与完整性校验")
    ap.add_argument("--status", action="store_true", help="打印资产状态（默认）")
    ap.add_argument("--record-sha", action="store_true", help="为本地已存在但在清单中未记录哈希的文件记录实际 SHA256")
    ap.add_argument("--only", default="", help="仅处理指定资产名，逗号分隔")
    ap.add_argument("--download", action="store_true", help="从 ModelScope 下载缺失文件（仅 modelscope 来源资产）")
    ap.add_argument("--json-out", default="data/eval/models_status_report.json")
    args = ap.parse_args()

    manifest = load_manifest()
    assets = manifest.get("assets", [])
    targets = [a for a in assets if not args.only or a["name"] in [x.strip() for x in args.only.split(",") if x.strip()]]

    if args.download:
        for asset in targets:
            src = asset.get("source") or {}
            if src.get("type") != "modelscope" or not src.get("repo"):
                print(f"[skip] {asset['name']}：来源非 ModelScope，请按清单手动放置")
                continue
            out_dir = ROOT / asset["local_dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                got = _download_modelscope(src["repo"], out_dir, only_file=src.get("file", ""),
                                           extensions=asset.get("extensions"))
                print(f"[downloaded] {asset['name']}：{len(got)} 个文件")
            except Exception as exc:  # noqa: BLE001
                print(f"[download-failed] {asset['name']}：{type(exc).__name__}: {exc}")
        args.record_sha = True

    if args.record_sha:
        for asset in assets:
            local_dir = ROOT / asset["local_dir"]
            expected = asset.setdefault("sha256", {})
            files = _asset_files(asset, local_dir)
            for rel in files:
                p = local_dir / rel
                if p.is_file() and not expected.get(rel):
                    expected[rel] = sha256_file(p)
                    print(f"[sha256] {asset['name']}/{rel} = {expected[rel]}", flush=True)
        manifest["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_manifest(manifest)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "assets": [check_asset(a) for a in targets],
    }
    for row in report["assets"]:
        print(f"{row['status']:8s} {row['name']:32s} {row['files_present']}/{row['files_expected']} files"
              + (f"  notes={row['notes']}" if row["notes"] else ""))
    out = ROOT / args.json_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    required_missing = [r["name"] for r in report["assets"] if r["required"] and r["status"] != "ok"]
    return 0 if not required_missing else 2


if __name__ == "__main__":
    sys.exit(main())
