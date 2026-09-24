"""B6+B7+B8+B9+B10 闭环测试：WS-LIVE、NG-LIVE 自检 + 基础正确性。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §6.2/§7.6。
WS-LIVE：单条样本8拍内 replacements>0 的比例>0；max_active≤8；slots_used≤32。
NG-LIVE：全局 gate_block_rate ∈ (0,1)。
不满足任一条 = 竞争/新奇门未生效，三数作废（这里先核单条样本级别，不是全考卷级别）。
"""
from __future__ import annotations

import sys

import torch

from s5_arch_blackboard import (
    B6FastLayer,
    B10Readout,
    Blackboard,
    run_one_sample_tick_loop,
)
from s5_b4_latency import make_b5_lif


def _fresh_lif5(beta: float = 0.9):
    return make_b5_lif(beta)


def test_blackboard_never_exceeds_capacity() -> None:
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    stats = run_one_sample_tick_loop(v, b6, b10, bb, lif5, y=3, t_steps=8, teach=True)
    assert stats["max_active"] <= 8
    assert stats["slots_used"] <= 32


def test_ng_live_gate_block_rate_in_open_interval() -> None:
    """NG-LIVE：至少要挡住一些、也不能全挡死。单条样本级检查，多样本取并集更稳。"""
    torch.manual_seed(1)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    total_blocked = 0
    total_cands = 0
    # 连续喂 5 条不同样本，观察新奇门在多拍下是否既挡过又放过（比单条样本更接近真实考卷场景）
    for i in range(5):
        v = torch.randn(1, 64) * (0.3 if i % 2 == 0 else 1.0)
        v = v / v.norm()
        stats = run_one_sample_tick_loop(v, b6, b10, bb, lif5, y=i % 20, t_steps=8, teach=True)
        total_blocked += stats["gate_block_rate"] * 24  # 8拍*3源
        total_cands += 24
    rate = total_blocked / total_cands
    assert 0.0 < rate < 1.0, f"gate_block_rate={rate} 不在开区间，NG-LIVE 未生效"


def test_replacements_happen_across_samples() -> None:
    """WS-LIVE：多条样本累计后 replacements 必须 > 0（黑板顶满后真的在换牌）。"""
    torch.manual_seed(2)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    total_replacements = 0
    for i in range(6):
        v = torch.randn(1, 64)
        v = v / v.norm()
        stats = run_one_sample_tick_loop(v, b6, b10, bb, lif5, y=i % 20, t_steps=8, teach=True)
        total_replacements += stats["replacements"]
    assert total_replacements > 0, "WS-LIVE 未生效：多条样本后仍从未换牌"


def test_wf_changes_after_teaching() -> None:
    """B6 局部规则确实改了 Wf（FAST-LIVE 雏形，单样本级）。"""
    torch.manual_seed(3)
    b6 = B6FastLayer()
    wf_init = b6.Wf.clone()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_one_sample_tick_loop(v, b6, b10, bb, lif5, y=5, t_steps=8, teach=True)
    assert not torch.allclose(b6.Wf, wf_init), "Wf 教学拍后应改变"


def test_exam_mode_does_not_move_wf() -> None:
    """考试拍 m=0，Wf 不动。"""
    torch.manual_seed(4)
    b6 = B6FastLayer()
    wf_init = b6.Wf.clone()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_one_sample_tick_loop(v, b6, b10, bb, lif5, y=None, t_steps=8, teach=False)
    assert torch.allclose(b6.Wf, wf_init), "考试拍 Wf 不应改变"


def test_t_info_full_pipeline_changes_with_true_time_reversal() -> None:
    """T-INFO 正式自检（完整链路版）：同一条样本、脉冲序列沿时间轴逆序后重跑，
    20 类分数必须发生变化。B9 黑板聚合 + B10 自身 LIF 记忆提供了跨拍混合，
    这正是 B5 单独一层做不到、需要等 B10 建出来才能验的那一条。
    """
    from s5_b4_latency import latency_encode

    def _run(spikes4: torch.Tensor, seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        b6 = B6FastLayer()
        b10 = B10Readout()
        bb = Blackboard()
        lif5 = _fresh_lif5()
        stats = run_one_sample_tick_loop(
            torch.zeros(1, 64), b6, b10, bb, lif5, y=5, t_steps=8, teach=False, spikes4_override=spikes4
        )
        return stats["acc10_logits"]

    torch.manual_seed(10)
    v = torch.randn(1, 64)
    v = v / v.norm()
    spikes4 = latency_encode(v, t_steps=8, g=1.0)
    spikes4_reversed = spikes4.flip(dims=[0])

    out_forward = _run(spikes4, seed=42)
    out_reversed = _run(spikes4_reversed, seed=42)

    assert not torch.allclose(out_forward, out_reversed), (
        "T-INFO 未生效：完整链路（B4→B10）对时间逆序仍不敏感，判为架构未生效"
    )


def test_logits_shape() -> None:
    torch.manual_seed(5)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    stats = run_one_sample_tick_loop(v, b6, b10, bb, lif5, y=1, t_steps=8, teach=True)
    assert stats["acc10_logits"].shape == (1, 20)


def test_b10_freeze_fc_rows_blocks_grad_on_frozen_rows() -> None:
    """B10Readout.freeze_fc_rows(rows)：反传后这些行梯度须为 0（旧类输出行冻结，
    §十/G4"已批手段"之一），未冻的行梯度不受影响。对齐 s5_embed_readout.py 的
    EmbedLifReadout.freeze_fc2_rows 同一套 hook 机制，用在 B10 上。
    """
    torch.manual_seed(6)
    b10 = B10Readout(n_cls=20)
    b10.freeze_fc_rows(range(0, 10))

    r64 = torch.randn(64)
    mem = b10.init_state()
    acc = torch.zeros(1, 20)
    for _ in range(8):
        spk, mem = b10.step(r64, mem)
        acc = acc + spk
    loss = acc.sum()
    loss.backward()

    assert b10.fc.weight.grad is not None
    assert torch.all(b10.fc.weight.grad[0:10] == 0.0), "冻结行梯度应为 0"
    assert torch.any(b10.fc.weight.grad[10:20] != 0.0), "未冻行梯度不应全为 0"
    assert torch.all(b10.fc.bias.grad[0:10] == 0.0)


def main() -> int:
    test_blackboard_never_exceeds_capacity()
    test_ng_live_gate_block_rate_in_open_interval()
    test_replacements_happen_across_samples()
    test_wf_changes_after_teaching()
    test_exam_mode_does_not_move_wf()
    test_t_info_full_pipeline_changes_with_true_time_reversal()
    test_logits_shape()
    test_b10_freeze_fc_rows_blocks_grad_on_frozen_rows()
    print("PASS test_s5_arch_blackboard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
