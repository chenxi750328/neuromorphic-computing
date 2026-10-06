"""Wf 初值方差对照实验探针：语义与确定性。

本探针是「喂裁示」的对照实验（不是设计变更、不进 gate）。本测试锁的是
「①号数 = full_arch 命中率、同种子确定性、std 记录正确」不会悄悄被改坏，
不锁具体分数（分数会随共享模块演进变化）。
"""
from __future__ import annotations

import sys

import chendong_n0_wf_std_experiment as m


def test_records_seed_and_wf_std_and_scores_in_range() -> None:
    r = m.run_stage1_with_wf_std(0, 0.05)
    assert r["seed"] == 0 and r["wf_init_std"] == 0.05
    assert 0.0 <= r["exam_first_full_arch"] <= 1.0
    assert 0.0 <= r["exam_first_hash_paired"] <= 1.0
    assert isinstance(r["line1_pass"], bool)
    assert r["line1_pass"] == (r["exam_first_full_arch"] >= r["exam_first_hash_paired"])


def test_same_seed_is_deterministic() -> None:
    a = m.run_stage1_with_wf_std(1, 0.15)
    b = m.run_stage1_with_wf_std(1, 0.15)
    assert a["exam_first_full_arch"] == b["exam_first_full_arch"]
    assert a["exam_first_hash_paired"] == b["exam_first_hash_paired"]


def test_default_seeds_are_three() -> None:
    assert m.SEEDS == (0, 1, 2), "默认仍 3 种子（写原 -latest 路径）"


def main() -> int:
    test_records_seed_and_wf_std_and_scores_in_range()
    test_same_seed_is_deterministic()
    test_default_seeds_are_three()
    print("PASS test_chendong_n0_wf_std_experiment")
    return 0


if __name__ == "__main__":
    sys.exit(main())
