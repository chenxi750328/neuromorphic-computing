#!/usr/bin/env python3
"""守卫暖启动：只有第 1 个 epoch 把 m 按 0。不跑训练。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_b6_warmup_probe import m_warmup


def test_only_epoch_zero_zeros_the_third_factor():
    assert m_warmup(-0.9, 0) == 0.0
    assert m_warmup(0.4, 0) == 0.0
    assert m_warmup(-0.9, 1) == -0.9
    assert m_warmup(0.2, 7) == 0.2
