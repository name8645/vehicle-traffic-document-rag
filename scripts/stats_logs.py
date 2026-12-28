# -*- coding: utf-8 -*-
"""观测日志统计脚本（方案书 §四 观测：日志样例与统计脚本）。

读取 logs/requests.jsonl，汇总请求量、耗时 P50/P95、命中数、拒答率、降级率、按配置分布。

用法:
    D:/Anaconda3/python.exe scripts/stats_logs.py
    D:/Anaconda3/python.exe scripts/stats_logs.py --log logs/requests.jsonl --json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(p * (len(s) - 1))))
    return round(s[idx], 2)


def summarize(path: Path) -> dict:
    rows: list[dict] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    latencies = [float(r.get("latency_ms", 0.0)) for r in rows]
    hit_counts = [int(r.get("hit_count", 0)) for r in rows]
    n = len(rows)
    return {
        "log_file": str(path),
        "requests": n,
        "latency_ms": {
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "max": round(max(latencies), 2) if latencies else 0.0,
        },
        "avg_hit_count": round(sum(hit_counts) / n, 2) if n else 0.0,
        "refused": sum(1 for r in rows if r.get("refused")),
        "refused_rate": round(sum(1 for r in rows if r.get("refused")) / n, 4) if n else 0.0,
        "degraded": sum(1 for r in rows if r.get("degraded")),
        "degraded_rate": round(sum(1 for r in rows if r.get("degraded")) / n, 4) if n else 0.0,
        "by_config": dict(Counter(str(r.get("config", "")) for r in rows)),
        "by_mode": dict(Counter(str(r.get("mode", "")) for r in rows)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / "logs" / "requests.jsonl"))
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args()
    summary = summarize(Path(args.log))
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"日志：{summary['log_file']}  请求数：{summary['requests']}")
        print(f"延迟 P50={summary['latency_ms']['p50']} ms  P95={summary['latency_ms']['p95']} ms  max={summary['latency_ms']['max']} ms")
        print(f"平均命中数={summary['avg_hit_count']}  拒答率={summary['refused_rate']:.2%}  降级率={summary['degraded_rate']:.2%}")
        print(f"按配置：{summary['by_config']}  按模式：{summary['by_mode']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
