"""从冻结评测集与当前检索器导出统一评测平台输入（无 LLM，结果可复算）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.evaluator import _recall  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402


def main() -> int:
    items = json.loads(Path("data/eval/eval_set.json").read_text(encoding="utf-8"))
    ans = [x for x in items if not x.get("should_refuse")]
    ret = HybridRetriever()
    rows = []
    for it in ans:
        tr = ret.retrieve(it["question"], config="C", top_k=5, city=it.get("city"))
        rows.append({
            "id": it["id"], "type": it.get("type", "unknown"), "question": it["question"],
            "gold_chunk_ids": it["gold_chunk_ids"],
            "top5": [h.chunk.chunk_id for h in tr.final_hits[:5]],
            "top20": [h.chunk.chunk_id for h in tr.fused_hits[:20]],
        })
    out = Path("data/eval/platform_input.json")
    out.write_text(json.dumps({"retrieval": rows, "vqa": [], "vision": [], "trajectory": []},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"exported {len(rows)} retrieval samples -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
