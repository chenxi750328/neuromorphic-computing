#!/usr/bin/env python3
"""reset-adam 探针单测：守护「只重置 B10 的 Adam state、不动别的块」。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_reset_adam_probe import ARMS, USE_IND, _reset_b10_adam


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(4, 4))


def test_reset_clears_only_b10_state() -> None:
    b10 = _Block()
    other = _Block()
    opt = optim.Adam([b10.w, other.w], lr=1e-3)
    # 先让两边都累积一步动量
    for p in (b10.w, other.w):
        p.grad = torch.ones_like(p)
    opt.step()
    assert b10.w in opt.state and other.w in opt.state
    _reset_b10_adam(opt, b10)
    assert b10.w not in opt.state          # B10 清空
    assert other.w in opt.state            # 别的块不动


def test_arms_and_answer_head() -> None:
    assert {a[0] for a in ARMS} == {"reset_adam_ewc_freeze", "reset_adam_plain"}
    assert USE_IND is False


if __name__ == "__main__":
    test_reset_clears_only_b10_state()
    test_arms_and_answer_head()
    print("ok")
