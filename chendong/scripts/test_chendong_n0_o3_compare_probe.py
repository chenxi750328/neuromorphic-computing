#!/usr/bin/env python3
"""O3 并排探针单测：20 条对半切开、并联层全 0、旧行冻结可还原。不跑训练。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_o3_compare_probe import (
    _freeze_linear_old_rows,
    _zero_init_layer,
    split_stages,
)


def test_split_stages_halves_twenty():
    rows = [{"i": i} for i in range(20)]
    first, second = split_stages(rows)
    assert [r["i"] for r in first] == list(range(10))
    assert [r["i"] for r in second] == list(range(10, 20))


def test_split_stages_rejects_other_lengths():
    try:
        split_stages([{"i": 0}])
    except ValueError as exc:
        assert "1" in str(exc)
    else:
        raise AssertionError("non-20 rows must raise")


def test_zero_init_layer_is_64_to_20_all_zero():
    layer = _zero_init_layer(0)
    assert tuple(layer.weight.shape) == (20, 64)
    assert tuple(layer.bias.shape) == (20,)
    assert torch.count_nonzero(layer.weight) == 0
    assert torch.count_nonzero(layer.bias) == 0


def test_freeze_old_rows_zeros_grad_and_restores():
    layer = _zero_init_layer(1)
    with torch.no_grad():
        layer.weight.fill_(0.3)
        layer.bias.fill_(0.1)
    restore = _freeze_linear_old_rows(layer, 10)
    loss = layer.weight.sum() + layer.bias.sum()
    loss.backward()
    assert torch.count_nonzero(layer.weight.grad[:10]) == 0
    assert torch.count_nonzero(layer.bias.grad[:10]) == 0
    assert int(torch.count_nonzero(layer.weight.grad[10:])) > 0
    with torch.no_grad():
        layer.weight.fill_(9)
        layer.bias.fill_(9)
    restore()
    assert torch.equal(layer.weight[:10], torch.full((10, 64), 0.3))
    assert torch.equal(layer.bias[:10], torch.full((10,), 0.1))
    assert torch.equal(layer.weight[10:], torch.full((10, 64), 9.0))
