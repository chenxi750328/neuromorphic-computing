"""STDP 指标口径复盘探针的结构守卫（不跑训练）。

锁 `chendong_n0_stdp_trigger_probe.py` 的窗口集合与复用 O2 探针统计口径的来源，
防止「W 集合被改」或「统计口径分叉」导致 §5.1 的塌缩判定失去可比性。
"""
from __future__ import annotations

from chendong_n0_o2_trigger_probe import _wf_stats
from chendong_n0_stdp_trigger_probe import WINDOWS, EPOCHS, _wf_stats as stdp_wf_stats


def test_windows_and_epochs_match_design() -> None:
    # 设计稿第 14 条：W=1/2/3、8 epoch
    assert WINDOWS == (1, 2, 3)
    assert EPOCHS == 8


def test_stats_shared_with_o2_probe() -> None:
    # 必须复用 O2 探针的同一口径，否则「整族同口径」不成立
    assert stdp_wf_stats is _wf_stats
