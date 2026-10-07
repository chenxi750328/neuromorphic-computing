#!/usr/bin/env python3
"""`chendong_n0_train.py`（N0 字表两阶段训练，含 EWC）直接单测守卫。

该脚本是真源 `N0架构与训练_高级模型设计_V0.md` 的落地件，含 **G4 已批手段 EWC**
（`_compute_fisher` / `_train_embed_ewc`），此前**无任何测试文件引用**。本文件卡死
它自身不变量：常数、`_compute_fisher` 的键/非负/形状/空行归零、`_acc_embed` 空行归零、
`_train_embed_ewc` 不就地改 `theta_star` 且真改网。
"""
from __future__ import annotations

import torch

import chendong_n0_train as T
from chendong_exam_facts import _facts
from s5_embed_readout import EmbedLifReadout
from s5_vocab import build_vocab


def _net_and_rows():
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    net = EmbedLifReadout(vocab, d_h=64, n_cls=T.N_CLS, t=8, beta=0.9)
    return net, rows


def test_constants_reflect_design() -> None:
    assert T.N_CLS == 20
    assert T.EPOCHS == 8
    assert T.LAMBDA_EWC == 100.0
    assert list(T.OLD_ROWS) == list(range(0, 10))  # 冻结旧行=前 10


def test_acc_embed_empty_rows_returns_zero() -> None:
    net, _ = _net_and_rows()
    assert T._acc_embed(net, [], "exam") == 0.0


def test_compute_fisher_keys_match_trainable_params() -> None:
    net, rows = _net_and_rows()
    fisher = T._compute_fisher(net, rows[:3], "teach")
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    assert set(fisher.keys()) == trainable
    named = dict(net.named_parameters())
    for n, f in fisher.items():
        assert f.shape == named[n].shape


def test_compute_fisher_is_non_negative() -> None:
    net, rows = _net_and_rows()
    fisher = T._compute_fisher(net, rows[:3], "teach")
    assert all(bool((v >= 0).all()) for v in fisher.values())
    # 非全零（真算了梯度平方）
    assert any(float(v.sum()) > 0 for v in fisher.values())


def test_compute_fisher_empty_rows_is_zeros_no_div_by_zero() -> None:
    net, _ = _net_and_rows()
    fisher = T._compute_fisher(net, [], "teach")
    assert fisher  # 仍返回每个可训参数的键
    assert all(bool((v == 0).all()) for v in fisher.values())


def test_train_embed_ewc_does_not_mutate_theta_star() -> None:
    net, rows = _net_and_rows()
    fisher = T._compute_fisher(net, rows[:3], "teach")
    theta_star = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}
    before = {n: v.clone() for n, v in theta_star.items()}
    opt = torch.optim.Adam(net.parameters(), lr=T.LR)
    T._train_embed_ewc(net, opt, rows[:3], "teach", 1, fisher, theta_star, T.LAMBDA_EWC)
    for n in theta_star:
        assert torch.equal(before[n], theta_star[n])  # θ* 只读参照，不得就地改


def test_train_embed_ewc_changes_network_weights() -> None:
    net, rows = _net_and_rows()
    fisher = T._compute_fisher(net, rows[:3], "teach")
    theta_star = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}
    w0 = net.fc2.weight.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=T.LR)
    T._train_embed_ewc(net, opt, rows[:3], "teach", 1, fisher, theta_star, T.LAMBDA_EWC)
    assert not torch.allclose(w0, net.fc2.weight)


def test_train_embed_ewc_lambda_zero_still_runs() -> None:
    # lam=0 时 EWC 项恒零，应等价于普通 CE 一步：不崩、参数照改
    net, rows = _net_and_rows()
    fisher = T._compute_fisher(net, rows[:3], "teach")
    theta_star = {n: p.detach().clone() for n, p in net.named_parameters() if p.requires_grad}
    w0 = net.fc2.weight.detach().clone()
    opt = torch.optim.Adam(net.parameters(), lr=T.LR)
    T._train_embed_ewc(net, opt, rows[:3], "teach", 1, fisher, theta_star, 0.0)
    assert not torch.allclose(w0, net.fc2.weight)
