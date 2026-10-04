#!/usr/bin/env python3
"""B10 训练域对照探针单测：守两臂定义 + b10_side 确实同时上「单开优化器 + 隔离反传」。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_b10_side_probe as p


def test_arms_defined() -> None:
    names = {a[0] for a in p.ARMS}
    assert names == {"baseline", "b10_side"}
    assert len(p.SEEDS) == 3


def test_b10_side_sets_both_knobs() -> None:
    base = next(a for a in p.ARMS if a[0] == "baseline")
    side = next(a for a in p.ARMS if a[0] == "b10_side")
    assert base[1] is False and base[2] is False
    assert side[1] is True and side[2] is True  # 单开优化器 + 切断反传


if __name__ == "__main__":
    test_arms_defined()
    test_b10_side_sets_both_knobs()
    print("ok")
