#!/usr/bin/env python3
"""O8 每拍交叉熵对照探针单测：守两臂定义 + 种子覆盖 + 默认三种子不覆盖原日期证据。"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_o8_compare_probe as p


def test_arms_defined() -> None:
    names = {name for name, _ in p.ARMS}
    assert names == {"baseline", "o8"}
    base = next(a for a in p.ARMS if a[0] == "baseline")
    o8 = next(a for a in p.ARMS if a[0] == "o8")
    assert base[1] is False  # 基线不做每拍交叉熵
    assert o8[1] is True  # O8 每拍一次、拍间截断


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
