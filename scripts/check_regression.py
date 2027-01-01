"""CI 指标退化门禁：Recall@5 下降 >1.5pp、TCR 下降 >2pp 自动阻断。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_platform.runner import flatten  # noqa: E402

MAX_DROPS = {
    "retrieval.recall_at_5": 0.015,
    "agent.tcr": 0.02,
    "vqa.objective_accuracy": 0.02,
    "vision.map_at_05": 0.015,
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--current", required=True)
    args = p.parse_args()
    base = flatten(json.loads(Path(args.baseline).read_text(encoding="utf-8")).get("flat", {}))
    cur = flatten(json.loads(Path(args.current).read_text(encoding="utf-8")).get("flat", {}))
    regressions = []
    for key, max_drop in MAX_DROPS.items():
        if key in base and key in cur and (base[key] - cur[key]) > max_drop + 1e-9:
            regressions.append({"metric": key, "baseline": base[key], "current": cur[key], "max_drop": max_drop})
    print(json.dumps({"ok": not regressions, "regressions": regressions}, ensure_ascii=False, indent=2))
    return 1 if regressions else 0


if __name__ == "__main__":
    raise SystemExit(main())
