#!/usr/bin/env python3
"""守卫门控臂：负的第三因子变成 0，正的一半不动。不跑训练。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_b6_gate_m_probe import m_nonneg


def test_negative_third_factor_is_dropped_and_positive_kept():
    assert m_nonneg(-0.9) == 0.0
    assert m_nonneg(0.0) == 0.0
    assert m_nonneg(0.2) == 0.2
