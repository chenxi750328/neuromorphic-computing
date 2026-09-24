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


def test_build_candidates_c3_uses_cumulative_not_instantaneous() -> None:
    """修法d（总裁已批准修改措施，反事实证据见 chendong_n0_score_fairness_probe.py：
    真跑3种子80拍循环，现稿口径(C1/C2累计、C3瞬时) vs 统一口径(三路都累计)
    选出的黑板竞争赢家，24-29%的拍次不一致——不是可忽略的量级，值得修）。

    直接测负责构造候选字典的函数 `_build_candidates`：C1/C2 用累计脉冲计数
    打分，C3 此前用当拍瞬时向量（latency单脉冲编码下每拍只有1维非零，非常
    稀疏），量纲和信息量都不对等。改成C3也用累计量（c3_cumsum）打分和取值，
    三路统一。

    核：`_build_candidates` 返回的 `candidates["C3"]` 里的向量，非零维数应该
    > 1（累计多拍后有多维非零），不该等于瞬时向量那种恰好1维非零的稀疏模式。
    """
    from s5_arch_blackboard import _build_candidates

    acc1 = torch.rand(64)
    acc_f = torch.rand(64)
    c3_cumsum = torch.rand(64) + 0.1  # 模拟累计多拍后的稠密向量：全部非零

    candidates = _build_candidates(acc1, acc_f, c3_cumsum)
    c3_candidate_vec = candidates["C3"][1]
    nnz = int((c3_candidate_vec.abs() > 1e-6).sum())
    assert nnz > 1, (
        f"candidates['C3'] 的向量应该用累计量(c3_cumsum，稠密)而不是瞬时量"
        f"(c3_vec，恰好1维非零)，实测非零维数={nnz}"
    )


def test_third_factor_signed_pulls_in_both_directions() -> None:
    """修法 b（总裁已批准修改措施，公式来源见设计文档 §7.4 正文补记）：
    第三因子从"只有非负的惊讶量级"（1-softmax[y]，恒>=0，Wf 只能单向变大）
    改成有符号版本 `third_factor_signed`（恒 in [-1,1]）——信息源不变，仍是
    直接从当前分类器读出来的量，不引入新的可学习参数，只是重新映射到有正负
    的区间：网络已经答对(softmax[y]>0.5)为正(LTP)，答错得离谱(softmax[y]<0.5)
    为负(LTD，此前完全没有这个方向)。测的是真实的源码函数，不是重新实现一遍。
    """
    from s5_arch_blackboard import third_factor_signed

    acc10_confident = torch.zeros(1, 20)
    acc10_confident[0, 5] = 8.0  # 全部脉冲押在类5，其余类为0

    m_correct = third_factor_signed(acc10_confident, y=5)  # 真值恰好是5：高置信度答对
    assert m_correct > 0.9, f"高置信度答对时应接近 +1，实测 {m_correct}"

    m_wrong = third_factor_signed(acc10_confident, y=7)  # 真值是7：模型全押错在5
    assert m_wrong < -0.9, f"高置信度答错时应接近 -1（旧公式做不到负值），实测 {m_wrong}"

    # 恒 in [-1,1]，随机多测几组不越界
    for y in range(20):
        m = third_factor_signed(acc10_confident, y=y)
        assert -1.0 <= m <= 1.0


def test_c3_cumsum_is_not_constant_across_different_inputs() -> None:
    """c3_cumsum_abs（B14 的 c3_k 原料）必须真的携带输入信息，不能是常数向量。

    Fable架构评审 2026-09-24 指出的真结构问题：latency 单脉冲编码下，逐维
    "绝对值累加"恒等于 1（每维只在各自的 t_i 发一次、幅值恒为 g），跟输入
    内容完全无关——已用 E1 验证过（5 次独立随机试验标准差精确为 0）。总裁
    已批准的修法 a：改成"按发放时刻加权"累加，早发（幅值大）权重高、晚发
    权重低，还原 latency 编码里真正携带信息的"发放时刻早晚"。

    本测试核修复后的效果：两个方向不同的随机输入，各自的 c3_cumsum_abs
    必须不同（改之前二者都是全 1 向量，必然相同）。
    """
    torch.manual_seed(0)
    b6_a = B6FastLayer()
    b10_a = B10Readout()
    bb_a = Blackboard()
    lif5_a = _fresh_lif5()
    v_a = torch.randn(1, 64)
    v_a = v_a / v_a.norm()
    stats_a = run_one_sample_tick_loop(v_a, b6_a, b10_a, bb_a, lif5_a, y=None, t_steps=8, teach=False)

    torch.manual_seed(0)
    b6_b = B6FastLayer()
    b10_b = B10Readout()
    bb_b = Blackboard()
    lif5_b = _fresh_lif5()
    v_b = torch.randn(1, 64) + 5.0  # 刻意用差异很大的另一份输入
    v_b = v_b / v_b.norm()
    stats_b = run_one_sample_tick_loop(v_b, b6_b, b10_b, bb_b, lif5_b, y=None, t_steps=8, teach=False)

    c3_a = stats_a["c3_cumsum_abs"]
    c3_b = stats_b["c3_cumsum_abs"]
    assert float(c3_a.std()) > 1e-4, "c3_cumsum_abs 修复后必须不是常数向量（标准差应远大于0）"
    assert not torch.allclose(c3_a, c3_b, atol=1e-4), "不同输入的 c3_cumsum_abs 必须不同"


def test_local_update_eligibility_trace_matches_forward_index_convention() -> None:
    """资格迹下标必须跟前向传播的 Wf 索引约定一致（Fable架构评审 2026-09-24 指出
    的真bug）：前向 `wf_in = s1 @ Wf.T`，即 `wf_in[j] = Σ_i s1[i]·Wf[j,i]`，
    Wf 是 [post=j, pre=i] 约定。局部规则的资格迹若写反（写成 outer(s1,sig) 而
    非 outer(sig,s1)），会把"pre=i0 一起活、post=j0 一起活"这条连接的更新
    错记到 Wf[i0,j0]（该位置实际对应 pre=j0→post=i0，跟真实活跃的连接不是
    同一条），而不是正确的 Wf[j0,i0]。

    用构造性输入核：s1 只在 i0 处为 1（其余 0），mem_f 只在 j0 处取很大正值
    （其余取很大负值，使 sigmoid 只在 j0 接近 1、其余接近 0）。更新后 Wf 里
    绝对值最大的元素应落在 [j0, i0]（前向里这条连接真正对应的位置）。
    """
    torch.manual_seed(7)
    b6 = B6FastLayer()
    b6.Wf.zero_()
    i0, j0 = 3, 50  # 刻意选两个不同的下标，转置 bug 才能被区分出来
    s1 = torch.zeros(1, 64)
    s1[0, i0] = 1.0
    mem_f = torch.full((1, 64), -20.0)
    mem_f[0, j0] = 20.0
    e = torch.zeros(64, 64)
    b6.local_update(s1, mem_f, e, m_t=1.0)

    flat_idx = int(b6.Wf.abs().argmax())
    got_j, got_i = divmod(flat_idx, 64)
    assert (got_j, got_i) == (j0, i0), (
        f"资格迹下标应落在 Wf[post={j0}, pre={i0}]（前向索引约定），"
        f"实测最大幅值落在 Wf[{got_j}, {got_i}]——下标跟前向传播不一致"
    )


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
    test_build_candidates_c3_uses_cumulative_not_instantaneous()
    test_third_factor_signed_pulls_in_both_directions()
    test_c3_cumsum_is_not_constant_across_different_inputs()
    test_local_update_eligibility_trace_matches_forward_index_convention()
    test_b10_freeze_fc_rows_blocks_grad_on_frozen_rows()
    print("PASS test_s5_arch_blackboard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
