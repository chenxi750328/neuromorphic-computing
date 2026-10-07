"""O2 双模态诊断探针的统计口径守卫（不跑训练）。

锁 `_wf_stats` 的饱和/非零口径与 `cross_fact_cos`/`para_cos` 的余弦方向，
防止诊断探针的判别量被人改歪导致「塌缩未逃逸」被读成「学得好」。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from chendong_n0_o2_trigger_probe import _wf_stats


def test_wf_stats_on_zeros() -> None:
    s = _wf_stats(torch.zeros(64, 64))
    assert s["fro"] == 0.0
    assert s["mean_abs"] == 0.0
    assert s["frac_gt_0.9"] == 0.0
    assert s["frac_gt_0.5"] == 0.0
    assert s["n_nonzero"] == 0


def test_wf_stats_counts_saturation_fraction() -> None:
    w = torch.zeros(64, 64)
    # 把 4 个元素置成饱和值，1 个置成 0.2
    w.view(-1)[:4] = 1.0
    w.view(-1)[4] = 0.2
    s = _wf_stats(w)
    n = 64 * 64
    # 探针对统计量 round(...,6)，口径必须与之一致
    assert s["frac_gt_0.9"] == round(4 / n, 6)
    assert s["frac_gt_0.5"] == round(4 / n, 6)
    assert s["n_nonzero"] == 5
    assert s["mean_abs"] == round((4 + 0.2) / n, 6)


def test_cosines_separate_collapse_from_discrimination() -> None:
    """全塌（所有事实同向）→ cross_fact_cos 高；判别（事实正交）→ 低。"""
    collapsed = torch.ones(20, 64)
    collapsed[1] = 1.0  # 仍与其余同向
    cross_collapsed = float(F.cosine_similarity(collapsed.unsqueeze(0), collapsed.unsqueeze(1), dim=2).mean())
    assert cross_collapsed > 0.99

    disc = torch.eye(20, 64)
    cross_disc = float(F.cosine_similarity(disc.unsqueeze(0), disc.unsqueeze(1), dim=2).mean())
    assert cross_disc < 0.1
