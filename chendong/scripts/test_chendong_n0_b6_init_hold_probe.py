#!/usr/bin/env python3
"""守卫初值保持：第三因子一律按 0。不跑训练。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_b6_init_hold_probe import m_hold


def test_hold_drops_every_third_factor():
    assert m_hold(-0.9) == 0.0
    assert m_hold(0.4) == 0.0
    assert m_hold(0.0) == 0.0
