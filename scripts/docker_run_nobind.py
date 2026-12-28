"""无 bind mount 启动本地验证容器（绕过 Windows Docker Desktop virtiofs 文件共享异常）。

适用场景：宿主机 virtiofs/grpcfuse 目录挂载报 `Invalid argument` 或卡死时使用。
做法：容器使用自带 Linux ext4 文件系统，通过 `docker cp` 把 data/models 灌入容器，
再通过环境变量让容器访问宿主机 llama-server（host.docker.internal:11434）。
正常机器仍推荐使用 `docker compose up --build -d`（挂载实时共享）。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LAUNCH_CODE = (
    "import os,pwd;"
    "st=pwd.getpwnam('appuser');"
    "os.system('chown -R appuser:appuser /app/data /app/models /app/logs');"
    "os.setgroups([]);os.setgid(st.pw_gid);os.setuid(st.pw_uid);"
    "os.execvp('uvicorn',['uvicorn','app.main:app','--host','0.0.0.0','--port','8000'])"
)


def run(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(args), flush=True)
    return subprocess.run(args, cwd=ROOT, check=check)


def main() -> None:
    ap = argparse.ArgumentParser(description="无 bind mount 运行 rag-app 容器（数据经 docker cp 灌入）")
    ap.add_argument("--name", default="vehicle-rag-app")
    ap.add_argument("--host-port", type=int, default=8001)
    ap.add_argument("--image", default="rag-app:latest")
    ap.add_argument("--build", action="store_true", help="先执行 docker compose build app")
    ap.add_argument("--recreate", action="store_true", help="若同名容器已存在则删除重建")
    args = ap.parse_args()

    if args.build:
        run(["docker", "compose", "build", "app"])

    exists = run(["docker", "inspect", args.name], check=False).returncode == 0
    if exists and not args.recreate:
        print(f"容器 {args.name} 已存在（如需重建加 --recreate）；直接 start。")
        run(["docker", "start", args.name])
        return
    if exists:
        run(["docker", "rm", "-f", args.name])

    run([
        "docker", "create", "--name", args.name, "--user", "root",
        "--entrypoint", "/opt/venv/bin/python",
        "-p", f"{args.host_port}:8000",
        "--env-file", ".env",
        # 容器内本地回退 profile 必须走 host.docker.internal；provider 与云端 key 由 .env 提供
        "-e", "LOCAL_LLM_BASE_URL=http://host.docker.internal:11434/v1",
        "--add-host", "host.docker.internal:host-gateway",
        "--restart", "unless-stopped",
        "-w", "/app",
        args.image,
        "-c", LAUNCH_CODE,
    ])

    for src in ("data/raw", "data/processed", "data/index", "data/eval", "models"):
        run(["docker", "cp", f"{src}/.", f"{args.name}:/app/{src}"])

    run(["docker", "start", args.name])
    print(f"容器已启动：http://127.0.0.1:{args.host_port}（健康检查 GET /health）")


if __name__ == "__main__":
    sys.exit(main())
