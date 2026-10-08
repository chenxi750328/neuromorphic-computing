#!/usr/bin/env python3
"""守卫前端分离度 `probe` 的同事实/跨事实/最近邻口径。

设计稿用这个量（同事实余弦、跨事实余弦、最近邻命中）判断编码器有没有把事实分开。
`chendong_n0_front_separation_probe.py` 此前零直接单测。这里换掉读检查点的
`_stage1`，只锁汇总公式。不读 body、不写 outbox。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_front_separation_probe as sep


class _Front:
    def __init__(self, table: dict[str, torch.Tensor]) -> None:
        self.table = table

    def _b1a_b2a_b3(self, text: str, _device: torch.device) -> torch.Tensor:
        return self.table[text]


def _patch(rows: list[dict], table: dict[str, torch.Tensor]) -> None:
    def _stage1(_ckpt: str):
        return rows, _Front(table)

    sep._stage1 = _stage1


def test_orthogonal_facts_separate_and_hit_themselves():
    rows = [
        {"teach": "t0", "exam": "e0", "label": 0},
        {"teach": "t1", "exam": "e1", "label": 1},
    ]
    eye = {
        "t0": torch.tensor([[1.0, 0.0]]),
        "e0": torch.tensor([[1.0, 0.0]]),
        "t1": torch.tensor([[0.0, 1.0]]),
        "e1": torch.tensor([[0.0, 1.0]]),
    }
    _patch(rows, eye)
    out = sep.probe("unused.pt")
    assert abs(out["same_fact_mean"] - 1.0) < 1e-6
    assert abs(out["cross_fact_mean"] - 0.0) < 1e-6
    assert out["nn_hit"] == "2/2"
    assert out["nn_hit_frac"] == 1.0
    assert out["teach_self_nn_hit"] == "2/2"


def test_swapped_exams_miss_and_cross_is_one():
    rows = [
        {"teach": "t0", "exam": "e0", "label": 0},
        {"teach": "t1", "exam": "e1", "label": 1},
    ]
    swapped = {
        "t0": torch.tensor([[1.0, 0.0]]),
        "e0": torch.tensor([[0.0, 1.0]]),
        "t1": torch.tensor([[0.0, 1.0]]),
        "e1": torch.tensor([[1.0, 0.0]]),
    }
    _patch(rows, swapped)
    out = sep.probe("unused.pt")
    assert abs(out["same_fact_mean"] - 0.0) < 1e-6
    assert abs(out["cross_fact_mean"] - 1.0) < 1e-6
    assert out["nn_hit"] == "0/2"
    assert out["per_row_nn"]["f00(0)"] == "f01(1)"
    assert out["per_row_nn"]["f01(1)"] == "f00(0)"


def test_one_exam_pulled_to_the_other_fact_hits_half():
    rows = [
        {"teach": "t0", "exam": "e0", "label": 0},
        {"teach": "t1", "exam": "e1", "label": 1},
    ]
    mixed = {
        "t0": torch.tensor([[1.0, 0.0]]),
        "e0": torch.tensor([[1.0, 0.0]]),
        "t1": torch.tensor([[0.0, 1.0]]),
        "e1": torch.tensor([[1.0, 0.0]]),
    }
    _patch(rows, mixed)
    out = sep.probe("unused.pt")
    assert abs(out["same_fact_mean"] - 0.5) < 1e-6
    assert abs(out["cross_fact_mean"] - 0.5) < 1e-6
    assert out["nn_hit"] == "1/2"
    assert out["per_row_nn"]["f01(1)"] == "f00(0)"
