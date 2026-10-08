#!/usr/bin/env python3
"""守卫新奇门停步口径。不读检查点，不跑外层。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_novelty_halt_probe import _no_slot_all_blocked


def test_all_blocked_and_no_live_slot():
    assert _no_slot_all_blocked("H2_no_live_new_slot", 4, 4, 0) is True


def test_other_stop_is_not_this_halt():
    assert _no_slot_all_blocked("H2_prop_gate_fail", 4, 4, 0) is False


def test_zero_candidates_is_not_a_block():
    assert _no_slot_all_blocked("H2_no_live_new_slot", 0, 0, 0) is False


def test_partial_block_is_not_all_blocked():
    assert _no_slot_all_blocked("H2_no_live_new_slot", 4, 3, 0) is False


def test_a_new_slot_keeps_the_loop_open():
    assert _no_slot_all_blocked("H2_no_live_new_slot", 4, 4, 1) is False
