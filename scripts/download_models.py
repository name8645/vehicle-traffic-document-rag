# -*- coding: utf-8 -*-
"""下载本地 embedding / rerank 模型（免 HuggingFace 直连）。

- embedding：ModelScope 仓库 `BAAI/bge-small-zh-v1.5`；
- rerank（默认）：hf-mirror 仓库 `BAAI/bge-reranker-base`（PyTorch，约 1.1GB，中文效果好，GPU 约 300ms/题）；
- rerank-onnx（轻量备选）：`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` 的 ONNX int8 量化版（118MB，CPU 可跑）。

用法:
    D:/Anaconda3/python.exe scripts/download_models.py
    D:/Anaconda3/python.exe scripts/download_models.py --only BAAI/bge-small-zh-v1.5
    D:/Anaconda3/python.exe scripts/download_models.py --only rerank
    D:/Anaconda3/python.exe scripts/download_models.py --only rerank-onnx

落盘目录：`models/<模型名>`，`app/config.py` 会自动优先使用本地目录。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

MS_LIST = "https://www.modelscope.cn/api/v1/models/{model}/repo/files?Revision=master&Root="
MS_DL = "https://www.modelscope.cn/api/v1/models/{model}/repo?Revision=master&FilePath={path}"
HF_DL = "https://hf-mirror.com/{repo}/resolve/main/{path}"
SKIP_MS = {"pytorch_model.bin", "README.md", ".gitattributes", "configuration.json"}

# rerank：默认 PyTorch 中文 cross-encoder；备选 ONNX int8 轻量模型
HF_MODELS: dict[str, dict] = {
    "rerank": {
        "repo": "BAAI/bge-reranker-base",
        "local": "bge-reranker-base",
        "files": [
            "config.json",
            "model.safetensors",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    },
    "rerank-onnx": {
        "repo": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "local": "mmarco-mMiniLMv2-L12-H384-v1",
        "files": [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
            "onnx/model_quint8_avx2.onnx",
        ],
    },
}


def fetch(url: str, dest: Path, expected: int = 0, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected and dest.stat().st_size == expected:
        print(f"  [skip] {dest.name} ({expected} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                expected_len = int(resp.headers.get("Content-Length") or expected or 0)
                got = 0
                with tmp.open("wb") as f:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        f.write(block)
                        got += len(block)
            if expected_len and tmp.stat().st_size != expected_len:
                raise IOError(f"size mismatch: got {tmp.stat().st_size}, want {expected_len}")
            tmp.replace(dest)
            print(f"  [ok] {dest.name} ({got} bytes)")
            return
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                raise
            print(f"  [retry {attempt}] {dest.name}: {e}")
            time.sleep(2 * attempt)


def download_modelscope(model: str) -> Path:
    target = MODELS_DIR / model.split("/")[-1]
    print(f"== {model} (modelscope) -> {target}")

    def walk(prefix: str = "") -> None:
        req = urllib.request.Request(
            MS_LIST.format(model=model) + urllib.parse.quote(prefix), headers={"User-Agent": "Mozilla/5.0"}
        )
        data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        for f in data.get("Data", {}).get("Files", []):
            name = f["Name"]
            rel = f"{prefix}/{name}" if prefix else name
            if f.get("Type") == "tree":
                walk(rel)
                continue
            if name in SKIP_MS:
                continue
            url = MS_DL.format(model=model, path=urllib.parse.quote(rel))
            fetch(url, target / rel, int(f.get("Size") or 0))

    walk()
    return target


def download_hf(name: str) -> Path:
    spec = HF_MODELS[name]
    target = MODELS_DIR / spec["local"]
    print(f"== {spec['repo']} (hf-mirror) -> {target}")
    for path in spec["files"]:
        url = HF_DL.format(repo=spec["repo"], path=path)
        fetch(url, target / path)
    return target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        action="append",
        help="可选：BAAI/bge-small-zh-v1.5、rerank（bge-reranker-base）、rerank-onnx（mmarco ONNX）；默认 embedding + rerank",
    )
    args = ap.parse_args()
    names = args.only or ["BAAI/bge-small-zh-v1.5", "rerank"]
    for n in names:
        if n in HF_MODELS:
            download_hf(n)
        else:
            download_modelscope(n)
    print("完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
