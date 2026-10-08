#!/usr/bin/env python3
"""守卫哈希臂停机汇总 `_pack`。

`chendong_n0_hash_halt_probe.py` 此前零直接单测。全景记「部分句子新奇度低于
0.15 停在第一步」。汇总若把后 10 题的标签门槛或 `k_stop==1` 数错，这条证据就假。
不读检查点、不跑前向。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_hash_halt_probe import _pack


def test_empty_pack_is_zero():
    out = _pack([])
    assert out["n"] == 0
    assert out["step1"] == 0
    assert out["step1_second"] == 0
    assert out["hits"] == 0
    assert out["hits_second"] == 0
    assert out["step1_labels"] == []


def test_step1_and_second_half_are_counted_apart():
    items = [
        {"label": 0, "k_stop": 1, "hit": 1, "stop": "H2"},
        {"label": 12, "k_stop": 1, "hit": 0, "stop": "H1"},
        {"label": 9, "k_stop": 6, "hit": 1, "stop": "H3"},
        {"label": 10, "k_stop": 2, "hit": 1, "stop": "H1"},
    ]
    out = _pack(items)
    assert out["n"] == 4
    assert out["step1"] == 2
    assert out["step1_second"] == 1
    assert out["hits"] == 3
    assert out["hits_second"] == 1
    assert out["step1_labels"] == [0, 12]
    assert out["k_counts"]["1"] == 2
    assert out["stop_counts"]["H1"] == 2
