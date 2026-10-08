#!/usr/bin/env python3
"""守卫旧床 L1 探针 `chendong_l0_l1_probe.py` 的两条不变量。

背景（质量活动 §2.2）：该探针此前零直接单测。L1 的资格迹斜率 `_sigma`
若被改成别的函数，和主路径 B6 的对照就失真。L1 声明「不改偏置、权重夹在 [-1,1]」。
本测试不跑 20 条考卷、不写 outbox。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_l0_l1_probe import ATAN_ALPHA, CLIP, _fresh, _sigma, _train_l1


def test_sigma_at_zero_is_half_alpha():
    mem = torch.zeros(4)
    got = _sigma(mem)
    assert torch.allclose(got, torch.full_like(mem, ATAN_ALPHA / 2.0))


def test_sigma_is_even_and_positive_and_falls_with_abs_mem():
    mem = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    got = _sigma(mem)
    assert torch.all(got > 0)
    assert torch.allclose(_sigma(mem), _sigma(-mem))
    assert float(got[0]) < float(got[1]) < float(got[2])
    assert float(got[4]) < float(got[3]) < float(got[2])


def test_l1_one_sample_does_not_touch_bias_and_stays_inside_clip():
    device = torch.device("cpu")
    net = _fresh(0, device)
    b1 = net.fc1.bias.detach().clone()
    b2 = net.fc2.bias.detach().clone()
    w1 = net.fc1.weight.detach().clone()
    _train_l1(net, [{"teach": "甲乙对照", "label": 3}], device)
    assert torch.equal(net.fc1.bias, b1)
    assert torch.equal(net.fc2.bias, b2)
    assert float(net.fc1.weight.abs().max()) <= CLIP + 1e-6
    assert float(net.fc2.weight.abs().max()) <= CLIP + 1e-6
    assert not torch.equal(net.fc1.weight, w1)
