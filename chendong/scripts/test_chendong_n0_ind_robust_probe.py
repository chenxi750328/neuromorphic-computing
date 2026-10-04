#!/usr/bin/env python3
"""5 种子稳健性探针单测：守三臂定义（基线与既有证据一致）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_ind_robust_probe import ARMS, SEEDS_5


def test_five_seeds() -> None:
    assert list(SEEDS_5) == [0, 1, 2, 3, 4]


def test_three_arms_defined() -> None:
    names = {a[0] for a in ARMS}
    assert names == {"baseline", "no_freeze", "ind"}


def test_baseline_is_freeze_and_b10() -> None:
    base = next(a for a in ARMS if a[0] == "baseline")
    assert base[1] is False and base[2] is True  # 不建独立头、冻行


def test_ind_is_independent_head_no_freeze() -> None:
    ind = next(a for a in ARMS if a[0] == "ind")
    assert ind[1] is True and ind[2] is False


if __name__ == "__main__":
    test_five_seeds()
    test_three_arms_defined()
    test_baseline_is_freeze_and_b10()
    test_ind_is_independent_head_no_freeze()
    print("ok")
