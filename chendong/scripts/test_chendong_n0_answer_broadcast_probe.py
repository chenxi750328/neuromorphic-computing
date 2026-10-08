#!/usr/bin/env python3
"""守卫答题广播探针的余弦 `_cos`。不读检查点。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_answer_broadcast_probe import _cos


def test_cosine_of_same_opposite_and_orthogonal():
    a = torch.tensor([1.0, 0.0])
    assert abs(_cos(a, a) - 1.0) < 1e-6
    assert abs(_cos(a, -a) - (-1.0)) < 1e-6
    assert abs(_cos(a, torch.tensor([0.0, 1.0]))) < 1e-6
