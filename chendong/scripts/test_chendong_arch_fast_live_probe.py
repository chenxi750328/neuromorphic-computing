#!/usr/bin/env python3
"""`chendong_arch_fast_live_probe.py` 的两把 FAST-LIVE 尺子单测（推进面）。

背景：官方 `chendong_n0_full_arch_train._six_checks` 的 FAST-LIVE = 「惊讶 1−p
**逐遍严格下降**」（零容差）；本探针旧版只判「**首末均值下降**」（允许中段反弹）。
两者**不是同一把尺**，对同一惊喜序列可给相反结论——本文件把这条差异卡死，
防止后人再把探针的弱尺 True 当官方过门（ISSUE §216 的转述错即源于此）。
"""
from __future__ import annotations

import chendong_arch_fast_live_probe as P


def test_strict_down_requires_every_step_lower() -> None:
    assert P._strict_down([0.9, 0.8, 0.7]) is True
    assert P._strict_down([0.9, 0.8001, 0.80]) is True


def test_strict_down_rejects_micro_rise() -> None:
    # 正是 2026-10-07 观察到的「0.00063 级微升」——官方尺就此翻 False。
    assert P._strict_down([0.9347, 0.9353]) is False
    assert P._strict_down([0.9, 0.8, 0.8001, 0.7]) is False


def test_strict_down_needs_at_least_two_points() -> None:
    assert P._strict_down([]) is False
    assert P._strict_down([0.9]) is False


def test_endpoint_down_only_compares_first_and_last() -> None:
    assert P._endpoint_down([0.9, 0.95, 0.8]) is True  # 中段反弹仍算「降」
    assert P._endpoint_down([0.8, 0.9]) is False
    assert P._endpoint_down([0.9]) is False


def test_two_rulers_diverge_on_the_recorded_shape() -> None:
    """实测形状（seed0）：先降后反弹再收——弱尺过、官方严格尺不过。"""
    surprise = [0.9535, 0.9120, 0.7736, 0.7064, 0.6613, 0.6738, 0.7422, 0.7054]
    assert P._endpoint_down(surprise) is True
    assert P._strict_down(surprise) is False
