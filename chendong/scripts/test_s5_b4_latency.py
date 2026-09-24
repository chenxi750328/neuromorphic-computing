"""B4 latency 编码器 + ArchStage1 测试：公式对、直通梯度对、T-INFO 自检（B4→B5 前缀版）。"""
from __future__ import annotations

import sys

import torch

from s5_arch_stage1 import ArchStage1
from s5_b4_latency import latency_encode, latency_ticks
from s5_vocab import build_vocab


def test_strongest_dim_fires_at_tick_zero() -> None:
    v = torch.zeros(1, 4)
    v[0, 2] = 1.0  # 最强维
    ticks = latency_ticks(v, t_steps=8)
    assert int(ticks[0, 2]) == 0


def test_weakest_nonzero_dim_fires_late() -> None:
    v = torch.tensor([[1.0, 0.01, 0.0, 0.0]])
    ticks = latency_ticks(v, t_steps=8)
    assert int(ticks[0, 0]) == 0
    assert int(ticks[0, 1]) >= 6  # 幅值很小，接近第7拍


def test_spike_sign_matches_input_sign() -> None:
    v = torch.tensor([[1.0, -1.0]])
    spikes = latency_encode(v, t_steps=8, g=1.0)  # [T,1,2]
    nz = spikes[:, 0, 0].nonzero(as_tuple=False)
    assert spikes[int(nz[0]), 0, 0] > 0
    nz2 = spikes[:, 0, 1].nonzero(as_tuple=False)
    assert spikes[int(nz2[0]), 0, 1] < 0


def test_only_one_tick_per_dim_nonzero() -> None:
    v = torch.randn(1, 8)
    spikes = latency_encode(v, t_steps=8, g=1.0)
    nonzero_per_dim = (spikes[:, 0, :] != 0).sum(dim=0)
    assert torch.all(nonzero_per_dim == 1)


def test_straight_through_gradient_equals_g() -> None:
    v = torch.tensor([[0.9, 0.1, -0.5]], requires_grad=True)
    spikes = latency_encode(v, t_steps=8, g=2.0)
    loss = spikes.sum()
    loss.backward()
    # 每一维的偏导应恒为 g（直通），不是硬 sign 的真导数（几乎处处为0）
    assert torch.allclose(v.grad, torch.full_like(v, 2.0))


def test_b5_alone_is_time_order_invariant_honest_finding() -> None:
    """真实发现（不是缺陷，是证据）：B5 单独一层对逐拍求和，是逐通道独立的
    leaky-integrate-and-fire，每通道在 8 拍窗口内只收到 1 个幅值恰好匹配阈值的
    脉冲（B4 每维单脉冲、g=1.0 配平到阈值 1.0），发放次数与「哪一拍到达」无关，
    只要落在窗口内就必发 1 次。因此逆序后 B5 的累计脉冲计数不变——这不代表
    B4 没有携带时间信息，而是B5单独一层不具备读出时间信息的机制（没有跨通道
    混合、没有多脉冲交互）。真正的 T-INFO 判据要在 B10 之后才有意义：B2a→B5
    是多通道汇入同一批读出神经元、且读出神经元自身带衰减记忆，那时先到的输入
    到读出时刻已经衰减、后到的还新鲜，顺序才会真正改变结果。
    B6–B10 未建时，先如实记录这条边界，不伪造一个会通过的 T-INFO。
    """
    torch.manual_seed(0)
    vocab = build_vocab(["甲乙丙丁", "戊己庚辛"])
    net = ArchStage1(vocab, d_h=8, t_steps=8, beta=0.9)
    v = torch.randn(1, 8)
    spikes = latency_encode(v, t_steps=8, g=1.0)
    out_forward = net.forward_from_current(v)

    spikes_reversed = spikes.flip(dims=[0])
    from s5_b4_latency import slow_core_forward

    out_reversed = slow_core_forward(spikes_reversed, net.lif5, t_steps=8)

    assert torch.allclose(out_forward, out_reversed), (
        "预期：B5单独一层对逆序不敏感（真实发现）。若此断言失败说明底层实现变了，"
        "需要重新核实这条边界结论，而不是删掉这条测试。"
    )


def test_stage1_runs_end_to_end_from_text() -> None:
    torch.manual_seed(0)
    vocab = build_vocab(["水在标准大气压下的沸点是100摄氏度"])
    net = ArchStage1(vocab, d_h=16, t_steps=8, beta=0.9)
    out = net.forward_from_text("标准气压下水几度沸腾")
    assert out.shape == (1, 16)


def main() -> int:
    test_strongest_dim_fires_at_tick_zero()
    test_weakest_nonzero_dim_fires_late()
    test_spike_sign_matches_input_sign()
    test_only_one_tick_per_dim_nonzero()
    test_straight_through_gradient_equals_g()
    test_b5_alone_is_time_order_invariant_honest_finding()
    test_stage1_runs_end_to_end_from_text()
    print("PASS test_s5_b4_latency")
    return 0


if __name__ == "__main__":
    sys.exit(main())
