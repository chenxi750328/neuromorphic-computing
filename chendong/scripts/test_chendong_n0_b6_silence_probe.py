#!/usr/bin/env python3
"""守卫 `chendong_n0_b6_silence_probe._aggregate_wf_in` 的统计口径（诊断探针）。

B6 沉默真因第一刀的结论（输入电流系统性为负、从不超阈值）全靠这个聚合函数
的口径。若有人把「>1.0 判阈」「<0 判负」或 n_ticks 的取法改掉，结论会被静默
改写，故用合成数据锁死。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_b6_silence_probe import _aggregate_wf_in


def test_aggregate_counts_above_threshold_strictly():
    # 每拍 (mean, max, neg_frac, above_thr_frac)
    per_tick = [
        (-2.0, 1.0, 0.9, 0.0),   # max 恰 1.0：不算「超过阈值」
        (-1.0, 1.5, 0.5, 0.1),   # max 1.5 > 1.0：算一拍「有超阈」
    ]
    out = _aggregate_wf_in(per_tick)
    assert out["n_ticks"] == 2
    assert out["n_ticks_any_above_thr"] == 1  # 严格 >1.0，1.0 不计
    assert out["frac_ticks_any_above_thr"] == 0.5
    assert out["wf_in_max_max"] == 1.5
    assert out["wf_in_mean_avg"] == -1.5
    assert out["wf_in_mean_min"] == -2.0
    assert out["wf_in_mean_max"] == -1.0
    assert out["neg_frac_avg"] == 0.7
    assert out["above_thr_frac_avg"] == 0.05


def test_aggregate_empty_is_safe():
    out = _aggregate_wf_in([])
    assert out["n_ticks"] == 0
    assert out["n_ticks_any_above_thr"] == 0
    assert out["frac_ticks_any_above_thr"] == 0.0
    # 空列表不除零
    assert out["wf_in_mean_avg"] == 0.0


if __name__ == "__main__":
    test_aggregate_counts_above_threshold_strictly()
    test_aggregate_empty_is_safe()
    print("ok")
