#!/usr/bin/env python3
"""`chendong_n0_full_arch_persistent_5seed.py` 的聚合语义单测（推进面）。

只测纯函数 `_summary`（不跑真训练）：门拒发计数、旧行冻结判定、六自检失败项提取。
"""
from __future__ import annotations

import chendong_n0_full_arch_persistent_5seed as P


def _row(seed, exam_second, retest_first, before, after, six):
    return {
        "seed": seed,
        "exam_second": exam_second,
        "retest_first": retest_first,
        "diag_exam_second": exam_second,
        "diag_retest_first": retest_first,
        "six_checks": six,
        "fc_old_rows_digest_before": before,
        "fc_old_rows_digest_after": after,
        "replayed_first_ten": False,
        "weight_changed_this_process": True,
        "scores_are_a_pass": False,
        "step_before": 80,
        "step_after": 160,
        "old_rows_frozen": before == after,
    }


def test_summary_counts_only_published_three_numbers() -> None:
    rows = [
        _row(0, 0.1, 0.7, "aa", "bb", {"all_six": True, "FAST-LIVE": True}),
        _row(1, None, None, "cc", "dd", {"all_six": False, "FAST-LIVE": False}),
    ]
    s = P._summary(rows)
    assert s["n_seeds"] == 2
    assert s["n_gate_published"] == 1
    assert s["retest_first_values"] == [0.7, None]
    assert s["diag_retest_first_values"] == [0.7, None]


def test_summary_extracts_failing_six_checks() -> None:
    rows = [
        _row(0, None, None, "a", "b",
             {"all_six": False, "FAST-LIVE": False, "LOOP-LIVE": True, "m_means_strictly_down": False}),
    ]
    s = P._summary(rows)
    entry = s["six_checks_by_seed"][0]
    assert entry["seed"] == 0
    assert entry["all_six"] is False
    assert set(entry["failing"]) == {"FAST-LIVE", "m_means_strictly_down"}


def test_summary_old_rows_frozen_matches_digest_equality() -> None:
    rows = [
        _row(0, 0.1, 0.7, "same", "same", {"all_six": True}),
        _row(1, 0.1, 0.7, "x", "y", {"all_six": True}),
    ]
    s = P._summary(rows)
    assert s["n_old_rows_frozen"] == 1
    assert s["n_replayed_first_ten"] == 0
    assert s["n_weight_changed"] == 2
