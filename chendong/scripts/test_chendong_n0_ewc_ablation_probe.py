#!/usr/bin/env python3
"""EWC/冻行归因消融探针的单测（只守护「四臂拆解正交」这一条不变式）。

真正的重放很慢、且是推进面证据，不在单测里跑网络；这里只保证臂定义不写错：
(T/F)×(T/F) 四种组合各出现一次，且答案头固定走 B10。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_ewc_ablation_probe import ARMS, IND_INPUT, USE_IND


def test_arms_cover_all_ewc_freeze_combinations() -> None:
    combos = {(use_ewc, use_freeze) for _name, use_ewc, use_freeze in ARMS}
    assert combos == {(True, True), (False, False), (True, False), (False, True)}


def test_arm_names_unique() -> None:
    names = [name for name, _e, _f in ARMS]
    assert len(names) == len(set(names))


def test_baseline_is_ewc_and_freeze() -> None:
    baseline = next(item for item in ARMS if item[0] == "baseline")
    assert baseline[1] is True and baseline[2] is True


def test_answer_head_is_b10() -> None:
    # 消融只切 EWC/冻行，答案头一律回到 B10（不引入独立头这个混淆项）。
    assert USE_IND is False
    assert IND_INPUT == "front"


if __name__ == "__main__":
    test_arms_cover_all_ewc_freeze_combinations()
    test_arm_names_unique()
    test_baseline_is_ewc_and_freeze()
    test_answer_head_is_b10()
    print("ok")
