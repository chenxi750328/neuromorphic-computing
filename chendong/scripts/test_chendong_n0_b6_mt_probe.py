#!/usr/bin/env python3
"""守卫第三因子符号汇总。不跑训练。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_b6_mt_probe import _summarize


def test_summarize_empty():
    assert _summarize([]) == {"n": 0, "neg_frac": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}


def test_summarize_all_negative():
    got = _summarize([-0.9, -0.9, -1.0])
    assert got["n"] == 3
    assert got["neg_frac"] == 1.0
    assert got["mean"] == round((-0.9 - 0.9 - 1.0) / 3, 6)
    assert got["min"] == -1.0
    assert got["max"] == -0.9


def test_summarize_mixed_sign():
    got = _summarize([-0.2, 0.4])
    assert got["neg_frac"] == 0.5
    assert got["mean"] == 0.1
    assert got["min"] == -0.2
    assert got["max"] == 0.4
