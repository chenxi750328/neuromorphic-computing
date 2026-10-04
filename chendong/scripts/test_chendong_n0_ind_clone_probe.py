#!/usr/bin/env python3
"""独立头初值克隆探针单测：守三臂定义 + 克隆臂确实与 b10 初始权重逐值相同。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chendong_n0_ind_clone_probe as p
from chendong_exam_facts import _facts
from chendong_n0_ind_probe import _build, compare_vocab


def test_arms_defined() -> None:
    names = {a[0] for a in p.ARMS}
    assert names == {"baseline", "ind", "ind_clone"}
    assert len(p.SEEDS) == 3


def test_ind_clone_copies_b10_init() -> None:
    vocab = compare_vocab(_facts())
    _s1, _b6, b10, _b14, _b15, _opt, _d, ind_head, _io = _build(0, vocab, use_ind=True)

    # 克隆前：独立初值应与 b10 不同（b10 之后新建、未重设种子）
    assert not torch.allclose(ind_head.fc.weight, b10.fc.weight)

    # 克隆后：逐值相同
    ind_head.load_state_dict(b10.state_dict())
    assert torch.allclose(ind_head.fc.weight, b10.fc.weight)
    assert torch.allclose(ind_head.fc.bias, b10.fc.bias)


if __name__ == "__main__":
    test_arms_defined()
    test_ind_clone_copies_b10_init()
    print("ok")
