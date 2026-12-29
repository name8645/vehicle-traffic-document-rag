# -*- coding: utf-8 -*-
"""本机 GPU 版统一启动入口：强制使用 D:\\Anaconda3\\python.exe + GPU PyTorch 启动 FastAPI（含前端静态产物）。

用法：
    D:/Anaconda3/python.exe scripts/start_gpu.py
    # 即使用裸 python（可能解析到其它解释器）执行，也会自动切换到 D:\\Anaconda3\\python.exe 重新运行：
    python scripts/start_gpu.py

约束与保证：
- 解释器固定为 D:\\Anaconda3\\python.exe（可用 --python 指定其它 Anaconda 路径），并把其目录置于 PATH 首位；
- 启动前校验 torch 为 +cu 构建且 torch.cuda.is_available() 为真，避免误用 CPU PyTorch；
- 校验当前生效 LLM profile 可达（默认本地 GPU llama-server），不可达时拒绝启动以免展示降级结果。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = Path(r"D:\Anaconda3\python.exe")


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="以 D:\\Anaconda3 GPU 环境启动项目后端与前端")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--python", default=str(DEFAULT_PYTHON), help="指定的 Python 解释器路径")
    ap.add_argument("--no-llm-check", action="store_true", help="跳过启动前 LLM 可达性预检")
    args, unknown = ap.parse_known_args(argv)
    return args


def _reexec_if_needed(target_python: Path) -> None:
    target = target_python.resolve()
    current = Path(sys.executable).resolve()
    if os.path.normcase(str(current)) != os.path.normcase(str(target)):
        os.execv(str(target), [str(target), str(Path(__file__).resolve()), *sys.argv[1:]])


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    target_python = Path(args.python).resolve()
    if not target_python.is_file():
        print(f"[GPU 启动预检失败] Python 解释器不存在：{target_python}", file=sys.stderr)
        return 2
    _reexec_if_needed(target_python)

    # 保证子进程调用 python/pip 时也优先命中 D:\Anaconda3
    prefix = [str(target_python.parent), str(target_python.parent / "Scripts")]
    os.environ["PATH"] = os.pathsep.join(prefix + [p for p in os.environ.get("PATH", "").split(os.pathsep) if p])
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import torch

    exe = Path(sys.executable).resolve()
    ok_exe = os.path.normcase(str(exe)) == os.path.normcase(str(target_python))
    ok_torch = "+cu" in torch.__version__ and torch.cuda.is_available()
    print(f"[GPU 预检] python={exe} torch={torch.__version__} cuda_available={torch.cuda.is_available()}", flush=True)
    if not (ok_exe and ok_torch):
        print("[GPU 启动预检失败] 必须使用 D:\\Anaconda3 的 GPU 版 PyTorch。", file=sys.stderr)
        return 2

    from app.config import get_settings
    from app.generation.llm import LLMClient

    s = get_settings()
    if not args.no_llm_check:
        ok, detail = LLMClient().ping(timeout=30.0)
        print(f"[GPU 预检] LLM profile={s.llm_provider} model={s.llm_model} ping={ok} {detail}", flush=True)
        if not ok:
            print("[GPU 启动预检失败] 当前 LLM 服务不可达，请先启动本地 GPU llama-server 或检查模型配置。", file=sys.stderr)
            return 3

    import uvicorn

    print(f"[GPU 启动] uvicorn http://{args.host}:{args.port}（向量/重排 CUDA + {s.llm_provider}/{s.llm_model}）", flush=True)
    uvicorn.run("app.main:app", host=args.host, port=args.port, workers=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
