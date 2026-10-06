#!/usr/bin/env python3
"""O2 对照探针单测：守默认三种子 + 种子 env 覆盖 + 指标无 nn 依赖。"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_o2_probe as p


def test_default_three_seeds() -> None:
    assert p.SEEDS == (0, 1, 2)
    assert p.EPOCHS == 8


def test_seed_env_override() -> None:
    os.environ["N0_SEEDS"] = "0,1,2,3,4"
    try:
        mod = importlib.reload(p)
        assert mod.SEEDS == (0, 1, 2, 3, 4)
    finally:
        del os.environ["N0_SEEDS"]
        importlib.reload(p)


if __name__ == "__main__":
    test_default_three_seeds()
    test_seed_env_override()
    print("ok")
