"""打分口径公平性反事实探针：赢家一致性统计的语义。

探针只读、不进 gate 判据；本测试锁的是「统计口径与判定阈值」不会悄悄被改坏。
"""
from __future__ import annotations

import sys

import chendong_n0_score_fairness_probe as p


def test_one_seed_counts_add_up_to_ten_facts_times_eight_ticks() -> None:
    r = p.probe_one_seed(0)
    assert r["same_winner"] + r["diff_winner"] == 80, "10 条事实 × 8 拍 = 80 次比较"
    assert 0.0 <= r["diff_rate"] <= 1.0
    assert abs(r["diff_rate"] - r["diff_winner"] / 80) < 1e-9


def test_diff_rate_is_deterministic_per_seed() -> None:
    a = p.probe_one_seed(2)
    b = p.probe_one_seed(2)
    assert a["diff_rate"] == b["diff_rate"] and a["diff_winner"] == b["diff_winner"]


def test_default_seeds_are_three() -> None:
    assert p.SEEDS == (0, 1, 2), "默认仍 3 种子（写原 -latest 路径）"


def main() -> int:
    test_one_seed_counts_add_up_to_ten_facts_times_eight_ticks()
    test_diff_rate_is_deterministic_per_seed()
    test_default_seeds_are_three()
    print("PASS test_chendong_n0_score_fairness_probe")
    return 0


if __name__ == "__main__":
    sys.exit(main())
