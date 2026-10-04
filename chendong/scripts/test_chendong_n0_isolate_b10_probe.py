#!/usr/bin/env python3
"""隔离 B10 输入探针单测：守三臂定义 + 隔离开关确实切断了 B10 到上游的反传。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chendong_n0_isolate_b10_probe import ARMS, SEEDS
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard, run_one_sample_tick_loop
from s5_b4_latency import make_b5_lif


def test_arms_defined() -> None:
    names = {a[0] for a in ARMS}
    assert names == {"baseline", "b10_isolate", "b10_isolate_nofreeze"}
    assert len(SEEDS) == 3


def test_baseline_not_isolated() -> None:
    base = next(a for a in ARMS if a[0] == "baseline")
    assert base[1] is False and base[2] is True


def _grad_to_input(isolate: bool) -> float:
    """同一入参下，读出损失对输入端 r64 的反传是否被切断。

    这里直接把 acc10（累计读出）当损失，看输入 v 的梯度范数：不隔离时应 >0，
    隔离时 B10 输入被 detach，故沿这条路的梯度为 0。
    """
    torch.manual_seed(7)
    b6, b10 = B6FastLayer(), B10Readout()
    v = torch.randn(1, 64, requires_grad=True)
    stats = run_one_sample_tick_loop(
        v, b6, b10, Blackboard(), make_b5_lif(0.9), y=3, t_steps=8, teach=False,
        isolate_b10_input=isolate,
    )
    acc10 = stats["acc10_logits"]
    loss = acc10.sum()
    loss.backward()
    return 0.0 if v.grad is None else float(v.grad.abs().sum())


def test_isolation_cuts_b10_grad_to_input() -> None:
    with_grad = _grad_to_input(False)
    cut_grad = _grad_to_input(True)
    assert with_grad > 0.0            # 不隔离：读出损失会回灌到输入
    assert cut_grad == 0.0            # 隔离：这条反传被切断


if __name__ == "__main__":
    test_arms_defined()
    test_baseline_not_isolated()
    test_isolation_cuts_b10_grad_to_input()
    print("ok")
