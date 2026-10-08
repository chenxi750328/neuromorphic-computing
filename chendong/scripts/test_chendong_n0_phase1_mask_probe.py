#!/usr/bin/env python3
"""守卫阶段一掩码 `_ce_taught_only`：后 10 行不吃 0–9 标签的交叉熵。

`chendong_n0_phase1_mask_probe.py` 此前零直接单测。这条掩码是「阶段一 20 类
交叉熵把未教类电流压负」的对照开关。若切片条件被改反，对照臂就不再是对照。
不跑训练、不写检查点。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_phase1_mask_probe import _ce_taught_only


def test_label_below_10_puts_no_grad_on_untaught_rows():
    logits = torch.zeros(1, 20, requires_grad=True)
    loss = _ce_taught_only(logits, torch.tensor([3]))
    loss.backward()
    assert torch.allclose(logits.grad[0, 10:], torch.zeros(10))
    assert abs(float(logits.grad[0, 3]) - (0.1 - 1.0)) < 1e-5


def test_label_at_or_above_10_uses_all_twenty_rows():
    logits = torch.zeros(1, 20, requires_grad=True)
    loss = _ce_taught_only(logits, torch.tensor([15]))
    loss.backward()
    assert float(logits.grad[0, 15]) < 0
    assert float(logits.grad[0, 10:].abs().sum()) > 0
    assert abs(float(logits.grad[0, 15]) - (0.05 - 1.0)) < 1e-5


def test_non_twenty_way_logits_are_not_sliced():
    logits = torch.zeros(1, 10, requires_grad=True)
    loss = _ce_taught_only(logits, torch.tensor([3]))
    loss.backward()
    assert abs(float(logits.grad[0, 3]) - (0.1 - 1.0)) < 1e-5
    assert logits.grad.shape[-1] == 10
