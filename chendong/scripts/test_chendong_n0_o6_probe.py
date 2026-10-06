#!/usr/bin/env python3
"""O6 对照探针单测：守默认三种子 + 生长参数 + 种子 env 覆盖。"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_o6_probe as p


def test_defaults() -> None:
    assert p.SEEDS == (0, 1, 2)
    assert (p.TOP_M, p.G0, p.CAP) == (4, 0.1, 256)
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
    test_defaults()
    test_seed_env_override()
    print("ok")
