#!/usr/bin/env python3
"""`chendong_arch_fast_live_tolerance_probe.py` 只读容差诊断单测。"""
from __future__ import annotations

import chendong_arch_fast_live_tolerance_probe as T


def test_find_six_nested_arch_live() -> None:
    doc = {"results": [{"arch_live": {"six_checks": {"surprise_epoch_means_phase1": [0.9, 0.8]}}}]}
    assert T._find_six(doc)["surprise_epoch_means_phase1"] == [0.9, 0.8]


def test_find_six_top_level() -> None:
    doc = {"surprise_epoch_means_phase1": [1.0]}
    assert T._find_six(doc)["surprise_epoch_means_phase1"] == [1.0]


def test_find_six_none_when_absent() -> None:
    assert T._find_six({"a": 1, "b": [{"c": 2}]}) is None


def test_strict_vs_endpoint_diverge() -> None:
    # 中段微升：严格尺 False、首末弱尺 True（正是 2026-10-07 观测形状）
    v = [0.94, 0.9347, 0.9353, 0.93]
    assert T._endpoint(v) is True
    assert T._strict(v) is False


def test_pass_abs_tolerance_boundary() -> None:
    v = [0.94, 0.9347, 0.9353, 0.93]  # 最大上升 0.0006
    assert T._pass_abs(v, 0.0005) is False
    assert T._pass_abs(v, 0.001) is True


def test_pass_rel_tolerance() -> None:
    v = [1.0, 0.999, 1.0]  # 第二步上升 ~0.001，相对 ~0.1%
    assert T._pass_rel(v, 0.0005) is False
    assert T._pass_rel(v, 0.002) is True


def test_max_rise_negative_when_monotone_down() -> None:
    assert T._max_rise([0.9, 0.8, 0.7]) < 0
    assert T._max_rise([0.9]) == 0.0


def test_max_rise_positive_equals_max_step_up() -> None:
    assert abs(T._max_rise([0.9, 0.8, 0.8006, 0.7]) - 0.0006) < 1e-12


def test_collect_and_all_pass_counts() -> None:
    doc = {
        "results": [
            {"seed": 0, "six_checks": {"surprise_epoch_means_phase1": [0.9, 0.8], "surprise_epoch_means_phase2": [0.7, 0.6]}},
            {"seed": 1, "six_checks": {"surprise_epoch_means_phase1": [0.9, 0.8], "surprise_epoch_means_phase2": [0.7, 0.7006]}},
        ]
    }
    rows = T._collect("x.json", doc)
    assert [r["seed"] for r in rows] == [0, 1]
    assert rows[0]["strict_pass"] is True
    assert rows[1]["strict_pass"] is False
    assert T._all_pass(rows, lambda r: r["strict_pass"]) == 1
