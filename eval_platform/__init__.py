"""统一评测平台：检索、视觉、VQA 与 Agent 轨迹指标可复算。"""
from eval_platform.metrics import (
    cer,
    map_at_05,
    retrieval_metrics,
    trajectory_metrics,
    vqa_metrics,
)
from eval_platform.runner import run_suite

__all__ = ["cer", "map_at_05", "retrieval_metrics", "trajectory_metrics", "vqa_metrics", "run_suite"]
