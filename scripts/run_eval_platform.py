"""运行统一评测平台：输入样本 JSON → 黑白 Markdown + 可复算原始 JSON。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_platform.runner import save_report, run_suite  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="评测样本 JSON 路径")
    p.add_argument("--out-dir", default="data/eval")
    p.add_argument("--gates", default="", help="可选门禁 JSON 路径")
    p.add_argument("--fail-on-gate", action="store_true", help="门禁失败时返回退出码 1（供 CI）")
    args = p.parse_args()
    spec = json.loads(Path(args.input).read_text(encoding="utf-8"))
    gates = json.loads(Path(args.gates).read_text(encoding="utf-8")) if args.gates else None
    result = run_suite(spec, gates)
    md, js = save_report(result, args.out_dir)
    print(f"报告：{md}\n原始结果：{js}\n门禁失败：{len(result['gates_failed'])} 项")
    for f in result["gates_failed"]:
        print(f"  - {f['gate']}: {f['actual']} {f['direction']} {f['threshold']}")
    return 1 if args.fail_on_gate and result["gates_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
