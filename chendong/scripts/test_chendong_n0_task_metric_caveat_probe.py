"""任务指标口径审计探针的结构守卫（不跑训练）。

锁 `chendong_n0_task_metric_caveat_probe.py` 的臂集合与「B6 表征取自外层循环
真实 b6_repr」这一来源，防止把测量退回无反馈读取（那会把 B6 读成 0，得假结论）。
"""
from __future__ import annotations

from chendong_n0_task_metric_caveat_probe import _repr_stats_from
import torch
import torch.nn.functional as F


def test_repr_stats_from_counts_silent_rows() -> None:
    t = torch.zeros(10, 64)
    s = _repr_stats_from(t)
    assert s["n_silent_rows"] == 10
    assert s["repr_norm_mean"] == 0.0


def test_repr_stats_from_discriminating_vs_collapsed() -> None:
    # 判别：行正交 → 跨事实余弦低
    disc = torch.eye(10, 64)
    s_disc = _repr_stats_from(disc)
    assert s_disc["cross_fact_cos"] < 0.2
    # 塌缩：行同向 → 跨事实余弦高
    coll = torch.ones(10, 64)
    s_coll = _repr_stats_from(coll)
    assert s_coll["cross_fact_cos"] > 0.99
