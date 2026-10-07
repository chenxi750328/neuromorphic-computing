#!/usr/bin/env python3
"""`s5_slow_fast.py`（包甲：慢核可冻 + 快层三因子）直接单测守卫。

该模块被设计稿 `N0架构与训练_高级模型设计_V0.md` 点名为「四个核心文件」之一
（`s5_encode` / `s5_substrate` / `s5_slow_fast` / `chendong_pack_jia`），此前
**无同名直接单测**（只被 `chendong_pack_jia.py` / `chendong_yi_ewc_probe.py` 间接带到）。
本文件把它的自身不变量卡死：无槽读零、写透传、快层槽分配（近且同类则覆盖否则新开、旧槽不擦）、
冻慢核、`ann_to_lif` 权重拷贝、`update_bptt` 真改慢核。
"""
from __future__ import annotations

import torch

from s5_slow_fast import SlowFast, ann_to_lif, freeze_slow
from s5_substrate import SmallLifReadout, SmallReadout


def _net(n_slots: int = 3) -> SlowFast:
    torch.manual_seed(0)
    return SlowFast(d_in=16, d_h=8, n_cls=5, t=4, n_slots=n_slots)


def test_read_returns_zeros_before_any_slot() -> None:
    net = _net()
    net.write(torch.randn(1, 16))
    out = net.read()
    assert out.shape == (1, 5)
    assert bool((out == 0).all())  # 无槽 → 全零，不猜答案


def test_write_delegates_and_returns_input() -> None:
    net = _net()
    x = torch.randn(1, 16)
    assert net.write(x) is x
    assert net.write(torch.randn(1, 16)) is not None


def test_first_update_fast_opens_slot_zero() -> None:
    net = _net()
    net.write(torch.randn(1, 16))
    loss = net.update_fast(torch.tensor([2]))
    assert isinstance(loss, float)
    assert int(net.slot_used.sum()) == 1
    assert net.slot_val[0].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]  # one-hot(yk)


def test_update_fast_near_same_class_overwrites_not_new_slot() -> None:
    net = _net()
    x = torch.randn(1, 16)
    net.write(x)
    net.update_fast(torch.tensor([2]))
    val0 = net.slot_val[0].clone()
    # 同一输入、同一类 → 近且同类 → 覆盖该槽，不新开
    net.update_fast(torch.tensor([2]))
    assert int(net.slot_used.sum()) == 1
    assert torch.equal(net.slot_val[0], val0)  # 同类覆盖不改标签


def test_update_fast_overwrite_blends_key_half_half() -> None:
    # 确定性构造「近且同类」：手动把槽键设为当前特征的 1.05 倍（余弦=1>0.4），
    # 触发覆盖分支后键应变为 0.5*旧键 + 0.5*当前特征。
    net = _net()
    x = torch.randn(1, 16)
    net.write(x)
    f = net.slow.features().detach()
    net.slot_used[0] = True
    net.slot_val[0].zero_()
    net.slot_val[0, 2] = 1.0
    net.slot_key[0] = 1.05 * f.mean(dim=0)
    old = net.slot_key[0].clone()
    net.update_fast(torch.tensor([2]))
    assert int(net.slot_used.sum()) == 1
    expected = 0.5 * old + 0.5 * f.mean(dim=0)
    assert torch.allclose(net.slot_key[0], expected, atol=1e-6)


def test_update_fast_different_class_opens_new_slot_and_keeps_old() -> None:
    net = _net()
    net.write(torch.randn(1, 16))
    net.update_fast(torch.tensor([2]))
    old_val = net.slot_val[0].clone()
    net.update_fast(torch.tensor([4]))  # 不同类 → 新开槽
    assert int(net.slot_used.sum()) == 2
    assert torch.equal(net.slot_val[0], old_val)  # 旧槽不擦


def test_update_fast_uses_capacity_then_wraps() -> None:
    net = _net(n_slots=2)
    for cls in (0, 1, 2):  # 3 条不同类、2 个槽 → 第 3 条走回绕，不崩
        net.write(torch.randn(1, 16))
        net.update_fast(torch.tensor([cls]))
    assert int(net.slot_used.sum()) <= 2


def test_read_finite_after_slots_used() -> None:
    net = _net()
    net.write(torch.randn(1, 16))
    net.update_fast(torch.tensor([1]))
    out = net.read()
    assert out.shape == (1, 5)
    assert torch.isfinite(out).all()


def test_freeze_slow_freezes_only_slow() -> None:
    net = _net()
    freeze_slow(net)
    assert all(not p.requires_grad for p in net.slow.parameters())


def test_update_bptt_returns_loss_and_changes_slow() -> None:
    net = _net()
    net.write(torch.randn(1, 16))
    opt = torch.optim.Adam(net.slow.parameters(), lr=1e-2)
    w0 = net.slow.fc1.weight.detach().clone()
    loss = net.update_bptt(torch.tensor([1]), opt)
    assert isinstance(loss, float)
    assert not torch.allclose(w0, net.slow.fc1.weight)  # 慢核真被反传改


def test_ann_to_lif_copies_weights_and_t() -> None:
    torch.manual_seed(1)
    ann = SmallReadout(d_in=16, d_h=8, n_cls=5)
    lif = ann_to_lif(ann, t=4)
    assert isinstance(lif, SmallLifReadout)
    assert lif.t == 4
    assert torch.allclose(lif.fc1.weight, ann.net[0].weight)
    assert torch.allclose(lif.fc1.bias, ann.net[0].bias)
    assert torch.allclose(lif.fc2.weight, ann.net[2].weight)
    assert torch.allclose(lif.fc2.bias, ann.net[2].bias)
