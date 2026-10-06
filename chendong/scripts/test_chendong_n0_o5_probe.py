#!/usr/bin/env python3
"""O5 对照探针单测：守臂定义（None + k 扫描）+ 默认三种子 + 种子 env 覆盖。"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_o5_probe as p


def test_arms_defined() -> None:
    # 基线 None + k 扫描 4/8/16/32
    assert p.KS == (4, 8, 16, 32)
    assert p.EPOCHS == 8


def test_default_three_seeds() -> None:
    assert p.SEEDS == (0, 1, 2)


def test_seed_env_override() -> None:
    os.environ["N0_SEEDS"] = "0,1,2,3,4"
    try:
        mod = importlib.reload(p)
        assert mod.SEEDS == (0, 1, 2, 3, 4)
    finally:
        del os.environ["N0_SEEDS"]
        importlib.reload(p)


if __name__ == "__main__":
    test_arms_defined()
    test_default_three_seeds()
    test_seed_env_override()
    print("ok")
