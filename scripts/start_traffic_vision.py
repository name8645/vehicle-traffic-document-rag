"""TrafficVision Agent 统一启动入口：Mode T/V/C 显存预检 + llama-server 与后端托管。

铁律：整机显存余量不足时不拉起本地模型；绝不停止或争抢其他进程（如用户后台检测任务）。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.vision.model_manager import SAFETY_MB, gpu_memory_mb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LLAMA_EXE = Path("D:/Docker/llama-cuda/llama-server.exe")
TEXT_MODEL = Path("E:/.lmstudio/Models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf")
REQUIREMENTS_MB = {"T": 5200, "V": 4500, "C": 1500}


def _wait_http(url: str, timeout_s: float = 120.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code < 500:
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def main() -> int:
    p = argparse.ArgumentParser(description="启动车辆交管视觉 Agent 服务")
    p.add_argument("--mode", choices=["T", "V", "C"], default="T", help="T=本地文本 / V=本地VLM / C=云端协同")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--llm-port", type=int, default=0,
                   help="llama-server 端口；默认 Mode V=11435（与 VisionLLMClient 默认本地 VLM 地址一致），其余 11434")
    p.add_argument("--vlm-model", default="", help="Mode V 的 VLM GGUF 路径")
    p.add_argument("--mmproj", default="", help="Mode V 的 mmproj 路径")
    p.add_argument("--backend-only", action="store_true", help="仅启动 FastAPI 后端")
    args = p.parse_args()
    if args.llm_port <= 0:
        args.llm_port = 11435 if args.mode == "V" else 11434

    mem = gpu_memory_mb()
    need = REQUIREMENTS_MB[args.mode] + SAFETY_MB
    if mem["total"] > 0 and mem["free"] < need and not args.backend_only:
        print(f"[拒绝启动] Mode {args.mode} 需要 {need} MiB（含 {SAFETY_MB} MiB 安全水位），"
              f"当前仅剩 {mem['free']} MiB；请等待显存释放或改用 --mode C / --backend-only")
        return 3
    print(f"[显存预检通过] Mode {args.mode} free={mem['free']} MiB / total={mem['total']} MiB")

    procs: list[subprocess.Popen] = []
    try:
        if not args.backend_only and args.mode in ("T", "V") and LLAMA_EXE.is_file():
            model = args.vlm_model or str(TEXT_MODEL)
            if args.mode == "V" and not (args.vlm_model and Path(args.vlm_model).is_file()):
                print("[拒绝启动] Mode V 必须通过 --vlm-model 指定已下载的 Qwen2.5-VL GGUF；不伪造视觉能力")
                return 3
            cmd = [str(LLAMA_EXE), "-m", model, "--alias", "traffic-vision", "--device", "CUDA0",
                   "-ngl", "99", "-fa", "on", "-c", "8192", "-np", "1", "--jinja", "-rea", "off",
                   "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--port", str(args.llm_port)]
            if args.mmproj:
                cmd.extend(["--mmproj", args.mmproj])
            log = (ROOT / "logs" / f"llama_mode_{args.mode}.log").open("ab")
            procs.append(subprocess.Popen(cmd, stdout=log, stderr=log))
            if not _wait_http(f"http://127.0.0.1:{args.llm_port}/v1/models"):
                print("[错误] 本地模型服务未就绪，请查看 logs/llama_mode_*.log")
                return 4
        backend_log = (ROOT / "logs" / f"backend_mode_{args.mode}.log").open("ab")
        backend_env = dict(os.environ)
        if args.mode == "V":
            # 确保 VisionLLMClient 指向本次启动的 llama-server（自定义端口时不依赖默认值）
            backend_env.setdefault("LOCAL_VLM_BASE_URL", f"http://127.0.0.1:{args.llm_port}/v1")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(args.port)],
            cwd=str(ROOT), stdout=backend_log, stderr=backend_log, env=backend_env,
        ))
        if not _wait_http(f"http://127.0.0.1:{args.port}/health"):
            print("[错误] 后端未就绪，请查看 logs/backend_mode_*.log")
            return 5
        print(f"[就绪] Mode {args.mode} -> http://127.0.0.1:{args.port}/health")
        while all(pr.poll() is None for pr in procs):
            time.sleep(1)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        for pr in procs:
            if pr.poll() is None:
                pr.terminate()
        for pr in procs:
            try:
                pr.wait(timeout=8)
            except Exception:
                pr.kill()


if __name__ == "__main__":
    raise SystemExit(main())
