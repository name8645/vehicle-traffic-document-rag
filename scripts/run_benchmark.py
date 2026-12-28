# -*- coding: utf-8 -*-
"""/chat 端到端压测：统计 P50 / P95 延迟、拒答率、降级率（方案书 §六 P95 延迟）。

用法（服务启动后）：
    D:/Anaconda3/python.exe scripts/run_benchmark.py --n 30
    D:/Anaconda3/python.exe scripts/run_benchmark.py --n 30 --concurrency 4 --out logs/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(int(round(p * (len(s) - 1))), len(s) - 1)
    return round(s[idx], 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/chat")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--query", default="机动车驾驶证记分周期是多少个月？满分是多少分？")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    def one(_):
        t0 = time.perf_counter()
        with httpx.Client(timeout=120.0) as client:
            r = client.post(args.url, json={"query": args.query, "mode": "json"})
            r.raise_for_status()
            body = r.json()
        return (time.perf_counter() - t0) * 1000, body

    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        results = list(ex.map(one, range(args.n)))
    wall = time.perf_counter() - t_all
    latencies = [x[0] for x in results]
    refused = sum(1 for _, b in results if b.get("refused"))
    degraded = sum(1 for _, b in results if b.get("degraded"))
    summary = {
        "n": len(latencies),
        "concurrency": args.concurrency,
        "wall_s": round(wall, 2),
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "mean_ms": round(statistics.mean(latencies), 2),
        "refused_rate": round(refused / max(1, len(results)), 4),
        "degraded_rate": round(degraded / max(1, len(results)), 4),
    }
    print(
        f"n={summary['n']} 并发={args.concurrency}  P50={summary['p50_ms']} ms  "
        f"P95={summary['p95_ms']} ms  均值={summary['mean_ms']} ms  拒答率={summary['refused_rate']:.2%}"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
