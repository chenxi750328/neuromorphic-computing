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
    CLIP_FAST,
    DECAY,
    ETA_FAST,
    GAMMA_ELIGIBILITY,
    RELEASE_BELOW,
    _score,
    run_one_sample_tick_loop,
)
from s5_arch_outer_loop import K_LOOP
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


def test_board_stores_thirty_two_slots() -> None:
    """黑板是 32 个槽，每槽 256 维。8 个已经亮着时，后面的空槽仍空着。"""
    from s5_arch_blackboard import D_SLOT, K_ACTIVE, K_SLOTS

    assert K_SLOTS == 32
    assert K_ACTIVE == 8
    assert D_SLOT == 256
    bb = Blackboard()
    assert tuple(bb.slot_vec.shape) == (32, 256)
    assert tuple(bb.slot_score.shape) == (32,)
    assert tuple(bb.slot_active.shape) == (32,)
    for i in range(8):
        vec = torch.zeros(64)
        vec[i] = 1.0
        bb.step({"C1": (1.0, vec)})
    extra = torch.zeros(64)
    extra[20] = 1.0
    bb.step({"C2": (2.0, extra)})
    assert tuple(bb.slot_vec.shape) == (32, 256)
    assert int(bb.slot_active.sum()) == 8
    assert int(bb.slot_active[8:].sum()) == 0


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


def test_block_rate_is_blocked_candidates_over_all_candidates() -> None:
    """挡住的比例是挡住条数除以全部候选。8 拍每拍 3 条、挡住 1 条，是 1/3。全部挡住是 1。"""
    bb = Blackboard()

    def block_one(cands):
        srcs = list(cands)
        return {
            "blocked": srcs[:1],
            "replacements": 0,
            "active_count": 0,
            "touched_slots": [],
        }

    bb.step = block_one
    stats = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        bb,
        _fresh_lif5(),
        y=None,
        t_steps=8,
        teach=False,
    )
    assert abs(stats["gate_block_rate"] - (8.0 / 24.0)) < 1e-6

    bb_all = Blackboard()

    def block_all(cands):
        return {
            "blocked": list(cands),
            "replacements": 0,
            "active_count": 0,
            "touched_slots": [],
        }

    bb_all.step = block_all
    all_blocked = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        bb_all,
        _fresh_lif5(),
        y=None,
        t_steps=8,
        teach=False,
    )
    assert all_blocked["gate_block_rate"] == 1.0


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


def test_fast_trace_carries_to_the_next_outer_step_and_stays_on_exam() -> None:
    """资格迹每拍累加，并跟 Wf 一起存。外层下一步接着用，不从零重积。
    考试不改这份迹。旧检查点没有 e 时按零载入。"""
    torch.manual_seed(4)
    b6 = B6FastLayer()
    b10 = B10Readout()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_one_sample_tick_loop(v, b6, b10, Blackboard(), lif5, y=5, t_steps=8, teach=True)
    e1 = b6.e.detach().clone()
    assert float(e1.abs().sum()) > 0
    assert "e" in b6.state_dict()

    b6_reset = B6FastLayer()
    b6_reset.load_state_dict(b6.state_dict())
    b6_reset.e.zero_()
    b6_reset.Wf.copy_(b6.Wf)
    v2 = torch.randn(1, 64)
    v2 = v2 / v2.norm()
    run_one_sample_tick_loop(v2, b6, b10, Blackboard(), _fresh_lif5(), y=5, t_steps=8, teach=True)
    run_one_sample_tick_loop(
        v2, b6_reset, B10Readout(), Blackboard(), _fresh_lif5(), y=5, t_steps=8, teach=True
    )
    assert not torch.allclose(b6.e, b6_reset.e)

    held = b6.e.detach().clone()
    wf_held = b6.Wf.detach().clone()
    run_one_sample_tick_loop(
        v2, b6, b10, Blackboard(), _fresh_lif5(), y=None, t_steps=8, teach=False
    )
    assert torch.equal(b6.e, held)
    assert torch.equal(b6.Wf, wf_held)

    old = {k: v.clone() for k, v in b6.state_dict().items() if k != "e"}
    fresh = B6FastLayer()
    fresh.load_state_dict(old)
    assert torch.equal(fresh.e, torch.zeros_like(fresh.e))
    assert torch.allclose(fresh.Wf, b6.Wf)

    older = {k: v.clone() for k, v in b6.state_dict().items() if k not in ("e", "Wf")}
    kept = B6FastLayer()
    held_wf = kept.Wf.detach().clone()
    kept.load_state_dict(older)
    assert torch.equal(kept.Wf, held_wf)
    assert torch.equal(kept.e, torch.zeros_like(kept.e))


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


def test_three_candidates_keep_their_own_counts() -> None:
    """三路各用自己的累计。慢核是 C1，快层是 C2，感觉直达是 C3。分是各自的二范数除以 8。"""
    from s5_arch_blackboard import _build_candidates

    acc1 = torch.zeros(1, 64)
    acc1[0, 0] = 8.0
    acc_f = torch.zeros(1, 64)
    acc_f[0, 1] = 4.0
    c3 = torch.zeros(64)
    c3[2] = 2.0
    got = _build_candidates(acc1, acc_f, c3)
    assert set(got) == {"C1", "C2", "C3"}
    assert torch.equal(got["C1"][1], acc1.squeeze(0))
    assert torch.equal(got["C2"][1], acc_f.squeeze(0))
    assert torch.equal(got["C3"][1], c3)
    assert abs(got["C1"][0] - 1.0) < 1e-5
    assert abs(got["C2"][0] - 0.5) < 1e-5
    assert abs(got["C3"][0] - 0.25) < 1e-5


def test_c1_is_the_running_slow_core_spike_count() -> None:
    """C1 是慢核已经发出的脉冲计数。注入那一拍过了，计数还留着。"""
    spikes = torch.zeros(8, 1, 64)
    spikes[0, 0, 0] = 1.0
    seen: list[torch.Tensor] = []

    class _Rec(Blackboard):
        def step(self, candidates):
            seen.append(candidates["C1"][1].detach().clone())
            return super().step(candidates)

    stats = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        _Rec(),
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=spikes,
    )
    assert len(seen) == 8
    assert float(seen[0][0]) == 1.0
    assert float(seen[-1][0]) == 1.0
    assert float(spikes[-1, 0, 0]) == 0.0
    assert torch.equal(seen[-1], stats["acc1_spikes"].squeeze(0))


def test_c2_is_the_running_fast_layer_spike_count() -> None:
    """C2 是快层已经发出的脉冲计数。慢核这一拍是静的，计数仍留在 C2 上。"""
    spikes = torch.zeros(8, 1, 64)
    seen: list[torch.Tensor] = []

    class _Rec(Blackboard):
        def step(self, candidates):
            seen.append(candidates["C2"][1].detach().clone())
            return super().step(candidates)

    board = _Rec()
    board.slot_active[0] = True
    board.slot_score[0] = 1.0
    board.slot_vec[0, :64] = 5.0
    stats = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        board,
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=spikes,
    )
    assert len(seen) == 8
    assert float(seen[0].abs().sum()) == 0.0
    assert float(seen[-1].abs().sum()) > float(seen[1].abs().sum()) > 0.0
    assert float(stats["acc1_spikes"].abs().sum()) == 0.0
    assert torch.equal(seen[-1], stats["acc_f_spikes"].squeeze(0))


def test_c3_is_the_running_time_weighted_injection() -> None:
    """C3 是按发放时刻加权的注入累计。早发的那一维，到第 7 拍还在。"""
    spikes = torch.zeros(8, 1, 64)
    spikes[0, 0, 0] = 1.0
    spikes[7, 0, 1] = 1.0
    spikes[3, 0, 2] = 2.0
    seen: list[torch.Tensor] = []

    class _Rec(Blackboard):
        def step(self, candidates):
            seen.append(candidates["C3"][1].detach().clone())
            return super().step(candidates)

    stats = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        _Rec(),
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=spikes,
    )
    assert len(seen) == 8
    assert abs(float(seen[0][0]) - 1.0) < 1e-5
    assert abs(float(seen[-1][0]) - 1.0) < 1e-5
    assert float(spikes[-1, 0, 0]) == 0.0
    assert abs(float(seen[-1][1]) - 0.0) < 1e-5
    assert abs(float(seen[-1][2]) - 2.0 * (1.0 - 3.0 / 7.0)) < 1e-5
    assert torch.allclose(seen[-1], stats["c3_cumsum_abs"])


def test_c3_adds_the_absolute_injection() -> None:
    """感觉直达加的是这一拍注入的绝对值。负的注入和正的一样大。"""
    neg = torch.zeros(8, 1, 64)
    neg[0, 0, 0] = -3.0
    pos = torch.zeros(8, 1, 64)
    pos[0, 0, 0] = 3.0

    def run(spikes: torch.Tensor) -> torch.Tensor:
        return run_one_sample_tick_loop(
            torch.zeros(1, 64),
            B6FastLayer(),
            B10Readout(),
            Blackboard(),
            make_b5_lif(beta=0.9),
            y=None,
            teach=False,
            spikes4_override=spikes,
        )["c3_cumsum_abs"]

    got_neg = run(neg)
    got_pos = run(pos)
    assert abs(float(got_neg[0]) - 3.0) < 1e-5
    assert float(got_neg[1:].abs().sum()) == 0.0
    assert torch.allclose(got_neg, got_pos)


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


def test_third_factor_is_twice_the_probability_minus_one() -> None:
    """m = 2·softmax[正确类] − 1。20 类一样时是 −0.9。两类打平是 0。"""
    from s5_arch_blackboard import third_factor_signed

    even = third_factor_signed(torch.zeros(1, 20), y=3)
    assert abs(even - (2.0 / 20.0 - 1.0)) < 1e-6
    tied = torch.full((1, 20), -100.0)
    tied[0, 0] = 0.0
    tied[0, 1] = 0.0
    assert abs(third_factor_signed(tied, y=0)) < 1e-5
    assert abs(third_factor_signed(tied, y=4) - (-1.0)) < 1e-5


def test_softmax_over_twenty_classes_sums_to_one() -> None:
    """softmax 把 20 类分数变成加起来等于 1 的比例。m 和惊讶用的是同一份。"""
    from chendong_n0_full_arch_train import _stop_surprise
    from s5_arch_blackboard import third_factor_signed

    acc = torch.zeros(1, 20)
    acc[0, 2] = 2.0
    acc[0, 6] = 1.0
    seen: dict[str, torch.Tensor] = {}
    real = torch.softmax

    def wrapped(x, dim=-1):
        out = real(x, dim=dim)
        seen["p"] = out.detach().clone()
        return out

    torch.softmax = wrapped
    try:
        m = third_factor_signed(acc, 2)
        surprise = _stop_surprise(acc, 2)
    finally:
        torch.softmax = real
    p = seen["p"]
    assert tuple(p.shape) == (1, 20)
    assert abs(float(p.sum()) - 1.0) < 1e-5
    assert abs(m - (2.0 * float(p[0, 2]) - 1.0)) < 1e-5
    assert abs(surprise - (1.0 - float(p[0, 2]))) < 1e-5
    assert abs(float(p[0, 2]) + surprise - 1.0) < 1e-5


def test_answer_head_short_answer_keeps_last_m_t_zero_but_m_step_t_nonzero() -> None:
    """答案串短答案路的**核心不变量**：`last_m_t==0` 而 `m_step_t!=0`。

    这是 2026-10-07 Wg 修复的安全边界，必须卡死：
    - 答案长度 `answer_supervise`（< 8）之后的补位拍 `m_t==0`；`last_m_t` 取
      「第 8 拍（最后一拍）」→ 短答案下**恒 0**（保持旧行为，O1 等探针不受影响）；
    - `m_step_t` 取「最后一次真正带调制那拍」→ **非 0**（Wg 局部规则靠它）。
    若将来有人把 `m_step_t` 误并回 `last_m_t`（或反之），本条会红。
    """
    import torch.optim as optim

    from s5_answer import AnswerReadout, answer_symbols, encode_answer

    torch.manual_seed(3)
    rows = [
        {"label": 100, "teach": "一", "answer": "100"},
        {"label": 10, "teach": "二", "answer": "10"},
    ]
    head = AnswerReadout(answer_symbols(rows))
    # 取一个答案长度为 2 的短答案，保证 8 拍里前 2 拍监督、其余是补位拍。
    short = "10"
    targets = encode_answer(short, head.symbols, 8)
    supervise_len = targets.index(len(head.symbols) - 1) + 1
    assert 0 < supervise_len < 8, "本用例要的是短答案（监督拍数 < 8）"

    b6, b10 = B6FastLayer(), B10Readout()
    opt = optim.Adam(
        list(b10.parameters()) + list(head.parameters()), lr=3e-3, weight_decay=0.0
    )
    v = torch.randn(1, 64)
    v = v / v.norm()
    stats = run_one_sample_tick_loop(
        v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
        y=None, t_steps=8, teach=True,
        online_ce=True, online_opt=opt,
        answer_head=head, answer_text=short,
    )
    assert stats["m_n"] == supervise_len, "只该在答案监督的那几拍累计 m"
    assert stats["last_m_t"] == 0.0, "短答案的最后一拍是补位、last_m_t 必须仍是 0（旧行为）"
    assert stats["m_step_t"] != 0.0, "m_step_t 必须取到最后一次真正带调制那拍（Wg 靠它）"


def test_label_path_m_step_t_equals_last_m_t() -> None:
    """`y=label`（20 类）路径：`m_step_t` 必须**逐值等于** `last_m_t`。

    这是 Wg 修复「对 O1 等走 y=label 路径的探针 no-op」的机械证据：
    该路径每一拍 m 都非零，故「最后一拍」就是「最后一次带调制那拍」。
    """
    torch.manual_seed(3)
    b6, b10 = B6FastLayer(), B10Readout()
    v = torch.randn(1, 64)
    v = v / v.norm()
    stats = run_one_sample_tick_loop(
        v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
        y=5, t_steps=8, teach=True,
    )
    assert stats["m_n"] == 8
    assert stats["last_m_t"] != 0.0
    assert stats["m_step_t"] == stats["last_m_t"], (
        "y=label 路径 m_step_t 必须等于 last_m_t，否则 O1 等探针会被本次修动到"
    )


def test_exam_third_factor_is_zero_even_with_a_label() -> None:
    """考试时第三因子是 0。标签还在参数上也不算。快层和资格迹因此不改。"""
    from s5_arch_blackboard import third_factor_signed

    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    b6.e.add_(0.4)
    wf = b6.Wf.clone()
    e = b6.e.clone()
    v = torch.randn(1, 64)
    v = v / v.norm()
    stats = run_one_sample_tick_loop(
        v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
        y=5, t_steps=8, teach=False,
    )
    assert stats["last_m_t"] == 0.0
    assert stats["m_n"] == 0
    assert torch.equal(b6.Wf, wf)
    assert torch.equal(b6.e, e)

    taught = run_one_sample_tick_loop(
        v, B6FastLayer(), B10Readout(), Blackboard(), make_b5_lif(beta=0.9),
        y=5, t_steps=8, teach=True,
    )
    assert taught["m_n"] == 8
    assert abs(taught["last_m_t"] - third_factor_signed(taught["acc10_logits"], 5)) < 1e-5
    assert taught["last_m_t"] != 0.0


def test_fast_layer_updates_once_per_sensory_tick() -> None:
    """快层每个感官拍改一次。8 拍是 8 次，不是一句结束才改一次。考试一次都不改。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    calls = {"n": 0}
    real = b6.local_update

    def counting(s1, mem_f, e, m_t):
        calls["n"] += 1
        return real(s1, mem_f, e, m_t)

    b6.local_update = counting
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_one_sample_tick_loop(
        v, b6, B10Readout(), Blackboard(), make_b5_lif(beta=0.9),
        y=3, t_steps=8, teach=True,
    )
    assert calls["n"] == 8

    exam = B6FastLayer()
    exam_calls = {"n": 0}
    real_exam = exam.local_update

    def counting_exam(s1, mem_f, e, m_t):
        exam_calls["n"] += 1
        return real_exam(s1, mem_f, e, m_t)

    exam.local_update = counting_exam
    run_one_sample_tick_loop(
        v, exam, B10Readout(), Blackboard(), make_b5_lif(beta=0.9),
        y=3, t_steps=8, teach=False,
    )
    assert exam_calls["n"] == 0


def test_fast_update_uses_this_ticks_membrane() -> None:
    """这一拍改快层时，用的是这一拍刚算出的膜电位。8 拍各用各的。"""
    b6 = B6FastLayer()
    stepped: list[torch.Tensor] = []
    updated: list[torch.Tensor] = []
    real_step = b6.step
    real_update = b6.local_update

    def wrapped_step(s1, broadcast, mem):
        sf, mem_f = real_step(s1, broadcast, mem)
        stepped.append(mem_f.detach().clone())
        return sf, mem_f

    def wrapped_update(s1, mem_f, e, m_t):
        updated.append(mem_f.detach().clone())
        return real_update(s1, mem_f, e, m_t)

    b6.step = wrapped_step
    b6.local_update = wrapped_update
    spikes = torch.zeros(8, 1, 64)
    spikes[0, 0, 0] = 1.0
    spikes[4, 0, 2] = 1.0
    run_one_sample_tick_loop(
        torch.zeros(1, 64),
        b6,
        B10Readout(),
        Blackboard(),
        make_b5_lif(beta=0.9),
        y=1,
        t_steps=8,
        teach=True,
        spikes4_override=spikes,
    )
    assert len(stepped) == 8
    assert len(updated) == 8
    for got, used in zip(stepped, updated):
        assert torch.equal(got, used)
    assert not torch.equal(updated[0], updated[7])


def test_each_tick_m_uses_the_counts_so_far() -> None:
    """这一拍的 m 用的是这一拍已经累加的 20 类计数。第 0 拍还没发，m 是 −0.9。"""
    from s5_arch_blackboard import third_factor_signed

    b6 = B6FastLayer()
    b10 = B10Readout()
    with torch.no_grad():
        b10.fc.weight.zero_()
        b10.fc.bias.zero_()
        b10.fc.bias[4] = 0.6
    counts = torch.zeros(1, 20)
    seen: list[float] = []
    real_step = b10.step
    real_update = b6.local_update

    def wrapped_step(r64, mem):
        nonlocal counts
        spk, mem = real_step(r64, mem)
        counts = counts + spk.detach()
        return spk, mem

    def wrapped_update(s1, mem_f, e, m_t):
        expect = third_factor_signed(counts, 4)
        assert abs(float(m_t) - expect) < 1e-5
        seen.append(float(m_t))
        return real_update(s1, mem_f, e, m_t)

    b10.step = wrapped_step
    b6.local_update = wrapped_update
    run_one_sample_tick_loop(
        torch.zeros(1, 64),
        b6,
        b10,
        Blackboard(),
        make_b5_lif(beta=0.9),
        y=4,
        t_steps=8,
        teach=True,
        spikes4_override=torch.zeros(8, 1, 64),
    )
    assert len(seen) == 8
    assert abs(seen[0] - (2.0 / 20.0 - 1.0)) < 1e-5
    assert seen[1] > seen[0]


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


def test_eligibility_keeps_eight_tenths_then_steps_two_hundredths() -> None:
    """记分表先留下 0.8，再加这一拍的外积。Wf 加上 0.02 乘 m 乘这份记分表。"""
    b6 = B6FastLayer()
    b6.Wf.zero_()
    s1 = torch.zeros(1, 64)
    s1[0, 1] = 1.0
    mem = torch.full((1, 64), -20.0)
    mem[0, 4] = 20.0
    sig = torch.sigmoid(mem).squeeze(0)
    outer = torch.outer(sig, s1.squeeze(0))
    e0 = torch.full((64, 64), 0.5)
    e1 = b6.local_update(s1, mem, e0, m_t=1.0)
    expect_e = GAMMA_ELIGIBILITY * e0 + outer
    assert GAMMA_ELIGIBILITY == 0.8
    assert ETA_FAST == 0.02
    assert torch.allclose(e1, expect_e, atol=1e-6)
    expect_w = (ETA_FAST * expect_e).clamp(-CLIP_FAST, CLIP_FAST)
    assert torch.allclose(b6.Wf, expect_w, atol=1e-6)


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


def _one_ce_step(b10: B10Readout, opt: torch.optim.Optimizer, label: int) -> None:
    opt.zero_grad(set_to_none=True)
    mem = b10.init_state()
    acc = torch.zeros(1, 20)
    r64 = torch.randn(64)
    for _ in range(8):
        spk, mem = b10.step(r64, mem)
        acc = acc + spk
    torch.nn.functional.cross_entropy(acc, torch.tensor([label])).backward()
    opt.step()


def test_frozen_rows_still_move_until_adam_moments_cleared() -> None:
    torch.manual_seed(7)
    b10 = B10Readout(n_cls=20)
    opt = torch.optim.Adam(b10.parameters(), lr=3e-3)
    _one_ce_step(b10, opt, 0)
    b10.freeze_fc_rows(range(0, 10))
    before = b10.fc.weight[:10].detach().clone()
    _one_ce_step(b10, opt, 15)
    assert not torch.equal(before, b10.fc.weight[:10].detach()), "只清梯度时，旧动量仍会改冻行"

    torch.manual_seed(7)
    b10b = B10Readout(n_cls=20)
    optb = torch.optim.Adam(b10b.parameters(), lr=3e-3)
    _one_ce_step(b10b, optb, 0)
    b10b.freeze_fc_rows(range(0, 10))
    b10b.zero_frozen_adam_moments(optb)
    before_b = b10b.fc.weight[:10].detach().clone()
    _one_ce_step(b10b, optb, 15)
    assert torch.equal(before_b, b10b.fc.weight[:10].detach())


def test_frozen_class_bias_moments_are_cleared_too() -> None:
    """冻住的 10 个类，权重和偏置上的两份 Adam 动量都清掉。没冻的行动量还在。"""
    torch.manual_seed(8)
    b10 = B10Readout(n_cls=20)
    opt = torch.optim.Adam(b10.parameters(), lr=3e-3)
    _one_ce_step(b10, opt, 0)
    _one_ce_step(b10, opt, 15)
    w_state = opt.state[b10.fc.weight]
    b_state = opt.state[b10.fc.bias]
    assert float(w_state["exp_avg"][:10].abs().sum()) > 0
    assert float(b_state["exp_avg"][:10].abs().sum()) > 0
    kept_w = w_state["exp_avg"][10:].clone()
    kept_b = b_state["exp_avg"][10:].clone()
    kept_w2 = w_state["exp_avg_sq"][10:].clone()
    kept_b2 = b_state["exp_avg_sq"][10:].clone()
    b10.freeze_fc_rows(range(0, 10))
    b10.zero_frozen_adam_moments(opt)
    assert torch.equal(w_state["exp_avg"][:10], torch.zeros_like(w_state["exp_avg"][:10]))
    assert torch.equal(b_state["exp_avg"][:10], torch.zeros_like(b_state["exp_avg"][:10]))
    assert torch.equal(w_state["exp_avg_sq"][:10], torch.zeros_like(w_state["exp_avg_sq"][:10]))
    assert torch.equal(b_state["exp_avg_sq"][:10], torch.zeros_like(b_state["exp_avg_sq"][:10]))
    assert torch.equal(w_state["exp_avg"][10:], kept_w)
    assert torch.equal(b_state["exp_avg"][10:], kept_b)
    assert torch.equal(w_state["exp_avg_sq"][10:], kept_w2)
    assert torch.equal(b_state["exp_avg_sq"][10:], kept_b2)
    w0 = b10.fc.weight[:10].detach().clone()
    b0 = b10.fc.bias[:10].detach().clone()
    _one_ce_step(b10, opt, 15)
    assert torch.equal(b10.fc.weight[:10].detach(), w0)
    assert torch.equal(b10.fc.bias[:10].detach(), b0)


def test_wf_survives_state_dict() -> None:
    """Wf 必须进 state_dict。否则跨进程载入会把已学的快层突触重置。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b6.Wf.add_(0.25)
    fresh = B6FastLayer()
    fresh.load_state_dict(b6.state_dict())
    assert "Wf" in b6.state_dict()
    assert torch.allclose(fresh.Wf, b6.Wf)


def test_novelty_floor_passes_source_every_fourth_tick() -> None:
    """太像的候选前 3 拍挡住，第 4 拍该源必须放行。放行后重新计，再挡 3 拍。各源分开计。"""
    bb = Blackboard()
    vec = torch.zeros(64)
    vec[0] = 1.0
    bb.slot_vec[0, :64] = vec
    bb.slot_score[0] = 1.0
    bb.slot_active[0] = True
    blocked = []
    passed = []
    for t in range(1, 4):
        stats = bb.step({"C1": (1.0, vec.clone())})
        assert "C1" in stats["blocked"], t
        blocked.append(t)
    stats = bb.step({"C1": (1.0, vec.clone()), "C2": (1.0, vec.clone())})
    assert "C1" in stats["passed"]
    assert "C2" in stats["blocked"]
    passed.append(4)
    assert blocked == [1, 2, 3]
    assert passed == [4]
    for t in range(5, 8):
        stats = bb.step({"C1": (1.0, vec.clone())})
        assert "C1" in stats["blocked"], t
    stats = bb.step({"C1": (1.0, vec.clone())})
    assert "C1" in stats["passed"]


def test_sleep_log_skips_slots_released_the_same_tick() -> None:
    """同一拍写完又空掉的槽不进睡眠日志。本步仍记过这些槽，只是日志里没有。"""
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    log: list[dict] = []
    out = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        b6,
        b10,
        bb,
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=torch.zeros(8, 1, 64),
        write_log=log,
    )
    assert out["new_or_replaced_slots"], "零注入也应写过槽，否则没测到释放"
    assert int(bb.slot_active.sum()) == 0
    assert log == []


def test_forward_does_not_read_the_write_log() -> None:
    """前向不读黑板日志。日志里先放一条带原文和标签的记录，20 类分数不变，这条记录还在。"""
    torch.manual_seed(2)
    b6 = B6FastLayer()
    b10 = B10Readout()
    saved_b6 = {k: v.detach().clone() for k, v in b6.state_dict().items()}
    saved_b10 = {k: v.detach().clone() for k, v in b10.state_dict().items()}
    v = torch.randn(1, 64)
    v = v / v.norm()
    poison = {
        "vec64": torch.ones(64),
        "score": 99.0,
        "logits_at_broadcast": torch.full((1, 20), 50.0),
        "sentence": "不该被读到",
        "label": 7,
    }

    def once(log):
        fresh6, fresh10 = B6FastLayer(), B10Readout()
        fresh6.load_state_dict(saved_b6)
        fresh10.load_state_dict(saved_b10)
        out = run_one_sample_tick_loop(
            v, fresh6, fresh10, Blackboard(), make_b5_lif(beta=0.9),
            y=3, teach=False, write_log=log,
        )
        return out["acc10_logits"].detach().clone()

    empty: list[dict] = []
    filled = [poison]
    clean = once(empty)
    poisoned = once(filled)
    assert torch.equal(poisoned, clean)
    assert filled[0]["sentence"] == "不该被读到"
    assert filled[0]["label"] == 7
    assert len(filled) >= 1


def test_fast_layer_fires_from_the_previous_broadcast() -> None:
    """慢核静默时，上一拍广播仍能让快层发放。没有广播时快层也不发放。"""
    spikes = torch.zeros(8, 1, 64)
    quiet = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        Blackboard(),
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=spikes,
    )
    assert float(quiet["acc_f_spikes"].abs().sum()) == 0.0

    loud = Blackboard()
    loud.slot_active[0] = True
    loud.slot_score[0] = 1.0
    loud.slot_vec[0, :64] = 5.0
    driven = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        loud,
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=spikes,
    )
    assert float(driven["acc1_spikes"].abs().sum()) == 0.0
    assert float(driven["acc_f_spikes"].abs().sum()) > 0.0


def test_broadcast_reaches_the_fast_layer_on_the_next_tick() -> None:
    """黑板这一拍的广播，下一拍才送进快层。读出用的是这一拍的广播。第一拍快层拿到的是零。"""
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    seen: list[torch.Tensor] = []
    readout: list[torch.Tensor] = []
    broadcasts: list[torch.Tensor] = []
    real_step = b6.step
    real_readout = b10.step
    real_broadcast = bb.broadcast64

    def wrapped_step(s1, feedback, mem):
        seen.append(feedback.detach().clone())
        return real_step(s1, feedback, mem)

    def wrapped_readout(r64, mem):
        readout.append(r64.detach().clone())
        return real_readout(r64, mem)

    def wrapped_broadcast():
        got = real_broadcast()
        broadcasts.append(got.detach().clone())
        return got

    b6.step = wrapped_step
    b10.step = wrapped_readout
    bb.broadcast64 = wrapped_broadcast
    v = torch.zeros(1, 64)
    v[0, 0] = 1.0
    run_one_sample_tick_loop(
        v, b6, b10, bb, make_b5_lif(beta=0.9), y=None, teach=False,
    )
    assert len(seen) == 8 and len(broadcasts) == 8 and len(readout) == 8
    assert torch.equal(seen[0], torch.zeros(64))
    assert float(broadcasts[0].abs().sum()) > 0.0
    for t in range(8):
        assert torch.equal(readout[t], broadcasts[t])
    for t in range(1, 8):
        assert torch.equal(seen[t], broadcasts[t - 1])
    assert not torch.equal(readout[0], seen[0])


def test_slow_core_does_not_read_the_broadcast() -> None:
    """黑板上已有内容时，零注入的慢核仍然不发放。广播不进慢核。"""
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    bb.slot_active[0] = True
    bb.slot_score[0] = 1.0
    bb.slot_vec[0, :64] = 5.0
    out = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        b6,
        b10,
        bb,
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=torch.zeros(8, 1, 64),
    )
    assert float(bb.broadcast64().abs().sum()) > 0
    assert float(out["acc1_spikes"].abs().sum()) == 0.0


def test_new_write_decays_in_the_same_tick() -> None:
    """写完以后，这一拍就把新槽的分乘 0.9。乘完低于 0.05 的，同一拍释放。"""
    bb = Blackboard()
    vec = torch.zeros(64)
    vec[0] = 1.0
    bb.step({"C1": (1.0, vec)})
    assert bool(bb.slot_active[0])
    assert abs(float(bb.slot_score[0]) - 0.9) < 1e-5
    gone = Blackboard()
    gone.step({"C1": (0.05, vec)})
    assert int(gone.slot_active.sum()) == 0
    assert float(gone.slot_score[0]) == 0.0


def test_slot_decays_and_releases_below_threshold() -> None:
    """活跃槽每拍乘 0.9；低于 0.05 释放。刚好乘完仍不低于 0.05 的留下。"""
    bb = Blackboard()
    bb.slot_active[0] = True
    bb.slot_score[0] = 1.0
    bb.slot_active[1] = True
    bb.slot_score[1] = 0.06
    bb.step({})
    assert abs(float(bb.slot_score[0]) - 0.9) < 1e-6
    assert bool(bb.slot_active[0])
    assert abs(float(bb.slot_score[1]) - 0.054) < 1e-6
    assert bool(bb.slot_active[1])
    bb.slot_score[1] = 0.05
    bb.step({})
    assert not bool(bb.slot_active[1])
    assert float(bb.slot_score[1]) == 0.0


def test_only_lit_slots_decay_and_exact_release_line_stays() -> None:
    """只有亮槽乘 0.9。乘完正好 0.05 的留下。再低一档才空出来，分清零。没亮的槽不动。"""
    bb = Blackboard()
    line = torch.tensor(0.05)
    bb.slot_active[0] = True
    bb.slot_score[0] = line / 0.9
    bb.slot_active[1] = True
    bb.slot_score[1] = torch.nextafter(line, torch.tensor(0.0)) / 0.9
    bb.slot_active[2] = False
    bb.slot_score[2] = 0.8
    bb.slot_active[3] = False
    bb.slot_score[3] = 0.01
    bb.step({})
    assert bool(bb.slot_active[0])
    assert torch.equal(bb.slot_score[0], line)
    assert not bool(bb.slot_active[1])
    assert float(bb.slot_score[1]) == 0.0
    assert not bool(bb.slot_active[2])
    assert abs(float(bb.slot_score[2]) - 0.8) < 1e-6
    assert not bool(bb.slot_active[3])
    assert abs(float(bb.slot_score[3]) - 0.01) < 1e-6


def test_wf_update_clips_to_plus_minus_one() -> None:
    """同拍改权必须裁到 ±1。资格迹很大时，正的第三因子顶到 +1，负的顶到 −1。"""
    b6 = B6FastLayer()
    s1 = torch.zeros(1, 64)
    mem = torch.zeros(1, 64)
    e = torch.ones(64, 64) * 1000
    b6.Wf.fill_(0.5)
    b6.local_update(s1, mem, e, m_t=1.0)
    assert torch.allclose(b6.Wf, torch.ones_like(b6.Wf))
    e = torch.ones(64, 64) * 1000
    b6.Wf.fill_(-0.5)
    b6.local_update(s1, mem, e, m_t=-1.0)
    assert torch.allclose(b6.Wf, -torch.ones_like(b6.Wf))


def test_eligibility_trace_stays_above_one_when_the_weight_clips() -> None:
    """记分表可以大于 1。Wf 顶到 1 时，记分表仍大于 1。"""
    b6 = B6FastLayer()
    s1 = torch.ones(1, 64)
    mem = torch.full((1, 64), 20.0)
    e = torch.ones(64, 64) * 1000
    b6.Wf.fill_(0.5)
    e1 = b6.local_update(s1, mem, e, m_t=1.0)
    assert float(e1.min()) > 1.0
    assert float(b6.e.min()) > 1.0
    assert torch.allclose(b6.Wf, torch.ones_like(b6.Wf))


def test_broadcast_is_score_weighted_front_64() -> None:
    """广播只取亮槽前 64 维，按分加权。空黑板是零。没亮的槽不进和。"""
    bb = Blackboard()
    assert torch.equal(bb.broadcast64(), torch.zeros(64))
    a = torch.zeros(64)
    b = torch.zeros(64)
    a[0] = 4.0
    b[1] = 8.0
    bb.slot_active[0] = True
    bb.slot_score[0] = 1.0
    bb.slot_vec[0, :64] = a
    bb.slot_vec[0, 64:] = 9.0
    bb.slot_active[1] = True
    bb.slot_score[1] = 3.0
    bb.slot_vec[1, :64] = b
    bb.slot_active[2] = False
    bb.slot_score[2] = 100.0
    bb.slot_vec[2, 0] = 99.0
    got = bb.broadcast64()
    expect = (1.0 * a + 3.0 * b) / 4.0
    assert torch.allclose(got, expect, atol=1e-5)
    v = torch.zeros(64)
    v[0] = 8.0
    assert abs(_score(v) - 1.0) < 1e-6
    assert abs(_score(torch.ones(64) * 8) - 8.0) < 1e-4


def test_written_slot_keeps_the_tail_at_zero() -> None:
    """槽向量后面是零。写入只用前 64 维，其余维补零。"""
    bb = Blackboard()
    vec = torch.arange(64, dtype=torch.float32)
    bb.step({"C1": (0.5, vec)})
    idx = int(bb.slot_active.nonzero(as_tuple=False)[0])
    assert torch.equal(bb.slot_vec[idx, :64], vec)
    assert torch.equal(bb.slot_vec[idx, 64:], torch.zeros(bb.slot_vec.shape[1] - 64))


def test_empty_slot_fills_before_any_replacement() -> None:
    """还有空槽时，低分候选去填空槽，不换掉已经亮着的高分槽。"""
    bb = Blackboard()
    for i in range(7):
        bb.slot_active[i] = True
        bb.slot_score[i] = 0.9
        vec = torch.zeros(64)
        vec[i] = 1.0
        bb.slot_vec[i, :64] = vec
    low = torch.zeros(64)
    low[20] = 1.0
    stats = bb.step({"C1": (0.06, low)})
    assert stats["new_writes"] == 1
    assert stats["replacements"] == 0
    assert bool(bb.slot_active[7])
    assert torch.allclose(bb.slot_vec[7, :64], low)
    for i in range(7):
        assert float(bb.slot_vec[i, i]) == 1.0


def test_higher_score_is_written_before_the_lower_one() -> None:
    """同一拍里两条都过，分高的先占前面的空槽。字典里低分排在前面也不改这个次序。"""
    bb = Blackboard()
    low = torch.zeros(64)
    low[2] = 1.0
    high = torch.zeros(64)
    high[5] = 1.0
    bb.step({"C1": (0.2, low), "C3": (0.8, high)})
    assert torch.allclose(bb.slot_vec[0, :64], high)
    assert torch.allclose(bb.slot_vec[1, :64], low)
    assert abs(float(bb.slot_score[0]) - 0.8 * 0.9) < 1e-5
    assert abs(float(bb.slot_score[1]) - 0.2 * 0.9) < 1e-5


def test_full_board_replaces_only_a_strictly_lower_slot() -> None:
    """八槽都亮时，同分不换；只换掉分最低、且严格更低的那一槽。"""
    bb = Blackboard()
    for i in range(8):
        bb.slot_active[i] = True
        bb.slot_score[i] = 0.40
        vec = torch.zeros(64)
        vec[i] = 1.0
        bb.slot_vec[i, :64] = vec
    bb.slot_score[3] = 0.20
    marker = bb.slot_vec[3, :64].clone()
    tie = torch.zeros(64)
    tie[16] = 1.0
    stats = bb.step({"C1": (0.20, tie)})
    assert stats["replacements"] == 0
    assert torch.allclose(bb.slot_vec[3, :64], marker)
    winner = torch.zeros(64)
    winner[17] = 1.0
    stats = bb.step({"C2": (0.19, winner)})
    assert stats["replacements"] == 1
    assert torch.allclose(bb.slot_vec[3, :64], winner)
    for i in range(8):
        if i == 3:
            continue
        assert float(bb.slot_vec[i, i]) == 1.0


def test_full_board_writes_the_higher_score_onto_the_lowest_slot() -> None:
    """满板时先换最低槽。分高的占原来最低的槽，分低的再去换下一个最低槽。"""
    bb = Blackboard()
    for i in range(8):
        bb.slot_active[i] = True
        bb.slot_score[i] = 0.90
        vec = torch.zeros(64)
        vec[i] = 1.0
        bb.slot_vec[i, :64] = vec
    bb.slot_score[2] = 0.10
    bb.slot_score[5] = 0.30
    low = torch.zeros(64)
    low[20] = 1.0
    high = torch.zeros(64)
    high[21] = 1.0
    stats = bb.step({"C1": (0.40, low), "C3": (0.70, high)})
    assert stats["replacements"] == 2
    assert torch.allclose(bb.slot_vec[2, :64], high)
    assert torch.allclose(bb.slot_vec[5, :64], low)
    assert abs(float(bb.slot_score[2]) - 0.70 * 0.9) < 1e-5
    assert abs(float(bb.slot_score[5]) - 0.40 * 0.9) < 1e-5
    for i in (0, 1, 3, 4, 6, 7):
        assert float(bb.slot_vec[i, i]) == 1.0


def test_written_candidate_is_zero_padded_past_64() -> None:
    """写进槽的候选只有前 64 维，后面补零。"""
    bb = Blackboard()
    vec = torch.arange(64, dtype=torch.float)
    bb.step({"C1": (1.0, vec)})
    assert bool(bb.slot_active[0])
    assert torch.allclose(bb.slot_vec[0, :64], vec)
    assert torch.equal(bb.slot_vec[0, 64:], torch.zeros(192))


def test_three_candidates_are_each_zero_padded_to_256() -> None:
    """三路各自补到 256 维。分高的先占更早的空槽，后面仍是零。"""
    from s5_arch_blackboard import D_SLOT

    bb = Blackboard()
    c1 = torch.zeros(64)
    c2 = torch.zeros(64)
    c3 = torch.zeros(64)
    c1[1] = 1.0
    c2[2] = 2.0
    c3[3] = 3.0
    bb.step({"C1": (0.2, c1), "C2": (0.9, c2), "C3": (0.5, c3)})
    assert D_SLOT == 256
    assert torch.allclose(bb.slot_vec[0, :64], c2)
    assert torch.allclose(bb.slot_vec[1, :64], c3)
    assert torch.allclose(bb.slot_vec[2, :64], c1)
    for i in range(3):
        assert torch.equal(bb.slot_vec[i, 64:], torch.zeros(D_SLOT - 64))
    assert int(bb.slot_active.sum()) == 3


def test_sensory_direct_weights_early_injection_more() -> None:
    """感觉直达按 1−t/7 累加本拍注入的绝对值。第 0 拍权重 1，第 7 拍权重 0。"""
    spikes = torch.zeros(8, 1, 64)
    spikes[0, 0, 0] = 1.0
    spikes[7, 0, 1] = 1.0
    spikes[3, 0, 2] = 2.0
    stats = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        Blackboard(),
        _fresh_lif5(),
        y=None,
        t_steps=8,
        teach=False,
        spikes4_override=spikes,
    )
    c3 = stats["c3_cumsum_abs"]
    assert abs(float(c3[0]) - 1.0) < 1e-5
    assert abs(float(c3[1]) - 0.0) < 1e-5
    assert abs(float(c3[2]) - 2.0 * (1.0 - 3.0 / 7.0)) < 1e-5


def test_fast_layer_reads_slow_core_spikes_not_raw_injection() -> None:
    """快层的前突触是慢核脉冲。B4 注入没过慢核阈值时，快层不应把它当成脉冲。"""

    class _NoWrite(Blackboard):
        def step(self, candidates):
            return {
                "blocked": list(candidates),
                "passed": [],
                "replacements": 0,
                "new_writes": 0,
                "active_count": 0,
                "touched_slots": [],
            }

    spikes = torch.zeros(8, 1, 64)
    spikes[0, 0, 0] = 0.2
    b6 = B6FastLayer()
    with torch.no_grad():
        b6.Wf.zero_()
        b6.Wf[0, 0] = 10.0
    fired, _ = b6.step(spikes[0], torch.zeros(64), b6.init_state()[0])
    assert float(fired.sum()) > 0.0
    stats = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        b6,
        B10Readout(),
        _NoWrite(),
        make_b5_lif(beta=0.9),
        y=None,
        t_steps=8,
        teach=False,
        spikes4_override=spikes,
    )
    assert float(stats["acc_f_spikes"].sum()) == 0.0


def test_fast_layer_adds_slow_spikes_and_the_previous_broadcast() -> None:
    """快层电流是慢核脉冲经过 Wf，再加上上一拍广播。两路都在，不是只留一路。"""
    b6 = B6FastLayer()
    with torch.no_grad():
        b6.Wf.copy_(torch.eye(64))
    s1 = torch.zeros(1, 64)
    s1[0, 0] = 2.0
    broadcast = torch.zeros(64)
    broadcast[1] = 3.0
    seen: dict[str, torch.Tensor] = {}

    class _Rec(torch.nn.Module):
        def forward(self, cur, mem):
            seen["cur"] = cur.detach().clone()
            return torch.zeros_like(cur), mem

    b6.lif_f = _Rec()
    b6.step(s1, broadcast, torch.zeros(1, 64))
    expect = torch.zeros(1, 64)
    expect[0, 0] = 2.0
    expect[0, 1] = 3.0
    assert torch.allclose(seen["cur"], expect)


def test_readout_stays_silent_when_current_equals_one() -> None:
    """读出阈值是 1.0。电流正好等于 1.0 不发放，大于 1.0 才发放。"""
    b10 = B10Readout()
    with torch.no_grad():
        b10.fc.weight.zero_()
        b10.fc.bias.zero_()
        b10.fc.bias[0] = 1.0
    spk, _ = b10.step(torch.zeros(64), b10.init_state())
    assert float(spk[0, 0]) == 0.0
    with torch.no_grad():
        b10.fc.bias[0] = 1.0 + 1e-3
    spk, _ = b10.step(torch.zeros(64), b10.init_state())
    assert float(spk[0, 0]) == 1.0


def test_readout_carries_membrane_across_the_eight_ticks() -> None:
    """读出每一拍只吃这一拍的广播，膜电位留到下一拍。电流 0.6 单独一拍不发，留着膜才发。"""
    b10 = B10Readout()
    with torch.no_grad():
        b10.fc.weight.zero_()
        b10.fc.bias.zero_()
        b10.fc.bias[0] = 0.6
    spk0, mem = b10.step(torch.zeros(64), b10.init_state())
    assert float(spk0[0, 0]) == 0.0
    spk1, _ = b10.step(torch.zeros(64), mem)
    assert float(spk1[0, 0]) == 1.0
    fresh, _ = b10.step(torch.zeros(64), b10.init_state())
    assert float(fresh[0, 0]) == 0.0

    carried = b10.init_state()
    expect = 0.0
    for _ in range(8):
        spk, carried = b10.step(torch.zeros(64), carried)
        expect += float(spk[0, 0])
    assert expect > 0.0
    stats = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        b10,
        Blackboard(),
        _fresh_lif5(),
        y=None,
        t_steps=8,
        teach=False,
    )
    assert float(stats["acc10_logits"][0, 0]) == expect


def test_class_score_is_the_eight_tick_spike_count() -> None:
    """20 类分数是读出的脉冲计数。这一类 8 拍都发，分数是 8。其余类是 0。"""
    b10 = B10Readout()
    with torch.no_grad():
        b10.fc.weight.zero_()
        b10.fc.bias.zero_()
        b10.fc.bias[3] = 2.0
    stats = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        b10,
        Blackboard(),
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=torch.zeros(8, 1, 64),
    )
    logits = stats["acc10_logits"]
    assert tuple(logits.shape) == (1, 20)
    assert float(logits[0, 3]) == 8.0
    assert float(logits[0, :3].abs().sum()) == 0.0
    assert float(logits[0, 4:].abs().sum()) == 0.0


def test_readout_weight_is_twenty_by_sixty_four() -> None:
    """读出权重是 20 行、64 列。偏置是 20。一行全是 1 时，64 维全 1 的输入在这一类上是 64。"""
    b10 = B10Readout()
    assert tuple(b10.fc.weight.shape) == (20, 64)
    assert tuple(b10.fc.bias.shape) == (20,)
    with torch.no_grad():
        b10.fc.weight.zero_()
        b10.fc.bias.zero_()
        b10.fc.weight[3] = 1.0
    current = b10.fc(torch.ones(64))
    assert tuple(current.shape) == (20,)
    assert float(current[3]) == 64.0
    assert float(current[:3].abs().sum()) == 0.0
    assert float(current[4:].abs().sum()) == 0.0


def test_eight_ticks_do_not_depend_on_the_sentence() -> None:
    """8 拍走完才结束。一句只剩一个大数，和一句 64 维一样大，慢核都走 8 拍。"""
    peaked = torch.zeros(1, 64)
    peaked[0, 0] = 10.0
    flat = torch.ones(1, 64)
    counts = []
    for vec in (peaked, flat):
        lif = make_b5_lif(beta=0.9)
        n = {"n": 0}
        real = lif.forward

        def wrapped(cur, mem, _real=real, _n=n):
            _n["n"] += 1
            return _real(cur, mem)

        lif.forward = wrapped
        run_one_sample_tick_loop(
            vec,
            B6FastLayer(),
            B10Readout(),
            Blackboard(),
            lif,
            y=None,
            teach=False,
        )
        counts.append(n["n"])
    assert counts == [8, 8]


def test_eight_ticks_keep_the_same_sentence() -> None:
    """这 8 拍只编码这一句一次。开拍前亮着的槽，8 拍走完还在。"""
    import s5_b4_latency as b4

    seen: list[torch.Tensor] = []
    real = b4.latency_encode

    def wrapped(v64, t_steps, g=1.0):
        seen.append(v64.detach().clone())
        assert int(t_steps) == 8
        return real(v64, t_steps, g)

    bb = Blackboard()
    planted = torch.zeros(64)
    planted[2] = 1.0
    bb.slot_active[0] = True
    bb.slot_score[0] = 1.0
    bb.slot_vec[0, :64] = planted
    sentence = torch.zeros(1, 64)
    sentence[0, 4] = 3.0
    b4.latency_encode = wrapped
    try:
        run_one_sample_tick_loop(
            sentence,
            B6FastLayer(),
            B10Readout(),
            bb,
            make_b5_lif(beta=0.9),
            y=None,
            teach=False,
        )
    finally:
        b4.latency_encode = real
    assert len(seen) == 1
    assert torch.equal(seen[0], sentence)
    assert bool(bb.slot_active[0])
    assert torch.allclose(bb.slot_vec[0, :64], planted)


def test_empty_board_novelty_is_one_and_admits() -> None:
    """黑板还没有槽时，新奇度记 1，第一条候选直接写入。"""
    bb = Blackboard()
    cand = torch.ones(64)
    assert bb._novelty(cand) == 1.0
    stats = bb.step({"C1": (0.1, cand)})
    assert stats["blocked"] == []
    assert int(bb.slot_active.sum()) == 1


def test_higher_score_takes_the_earlier_empty_slot() -> None:
    """活着的候选按分从高到低写。低分在字典里更靠前，高分仍占前面的空槽。"""
    bb = Blackboard()
    low = torch.zeros(64)
    low[0] = 1.0
    high = torch.zeros(64)
    high[1] = 1.0
    bb.step({"low": (0.2, low), "high": (0.8, high)})
    assert float(bb.slot_vec[0, 1]) == 1.0
    assert abs(float(bb.slot_score[0]) - 0.72) < 1e-6
    assert float(bb.slot_vec[1, 0]) == 1.0
    assert abs(float(bb.slot_score[1]) - 0.18) < 1e-6


def test_novelty_just_below_threshold_is_blocked_and_just_above_enters() -> None:
    """新奇门用小于 0.15 才挡。0.85 余弦的新奇度落在线下，被挡；0.8499 过线，放行。"""
    ref = torch.zeros(64)
    ref[0] = 1.0

    def board() -> Blackboard:
        bb = Blackboard()
        bb.slot_vec[0, :64] = ref
        bb.slot_score[0] = 1.0
        bb.slot_active[0] = True
        return bb

    def vec(cos: float) -> torch.Tensor:
        v = torch.zeros(64)
        v[0] = cos
        v[1] = (1.0 - cos * cos) ** 0.5
        return v

    blocked = board()
    stats = blocked.step({"C1": (1.0, vec(0.85))})
    assert "C1" in stats["blocked"]
    assert int(blocked.slot_active.sum()) == 1

    opened = board()
    stats = opened.step({"C1": (1.0, vec(0.8499))})
    assert stats["blocked"] == []
    assert int(opened.slot_active.sum()) == 2


def test_novelty_equal_to_the_line_is_admitted() -> None:
    """新奇度恰好等于 0.15 放行。再小一截才挡。"""
    bb = Blackboard()
    bb.slot_vec[0, 0] = 1.0
    bb.slot_score[0] = 1.0
    bb.slot_active[0] = True
    cand = torch.ones(64)

    def at_line(_cand: torch.Tensor) -> float:
        return 0.15

    def under_line(_cand: torch.Tensor) -> float:
        return 0.149999

    bb._novelty = at_line
    admitted = bb.step({"C1": (1.0, cand)})
    assert admitted["blocked"] == []
    assert int(bb.slot_active.sum()) == 2

    blocked = Blackboard()
    blocked.slot_vec[0, 0] = 1.0
    blocked.slot_score[0] = 1.0
    blocked.slot_active[0] = True
    blocked._novelty = under_line
    denied = blocked.step({"C1": (1.0, cand)})
    assert "C1" in denied["blocked"]
    assert int(blocked.slot_active.sum()) == 1


def test_copy_of_one_lit_slot_is_blocked() -> None:
    """两条亮槽方向不同时，和其中一条相同的候选也要挡。不拿它们的平均放行。"""
    bb = Blackboard()
    a = torch.zeros(64)
    a[0] = 1.0
    b = torch.zeros(64)
    b[1] = 1.0
    bb.slot_vec[0, :64] = a
    bb.slot_vec[1, :64] = b
    bb.slot_score[0] = 1.0
    bb.slot_score[1] = 1.0
    bb.slot_active[0] = True
    bb.slot_active[1] = True
    assert bb._novelty(a) == 0.0
    stats = bb.step({"C1": (1.0, a.clone())})
    assert "C1" in stats["blocked"]
    assert int(bb.slot_active.sum()) == 2


def test_blocked_source_passes_on_the_fourth_tick() -> None:
    """同一个来源连续被挡三次，第四拍放行。放行之后重新计数，下一拍又被挡。"""
    from s5_arch_blackboard import MIN_PASS_EVERY_N

    assert MIN_PASS_EVERY_N == 4
    bb = Blackboard()
    planted = torch.zeros(64)
    planted[0] = 1.0
    bb.slot_active[0] = True
    bb.slot_score[0] = 1.0
    bb.slot_vec[0, :64] = planted
    copy = planted.clone()
    for _ in range(3):
        stats = bb.step({"C1": (0.4, copy)})
        assert stats["blocked"] == ["C1"]
        assert stats["passed"] == []
        assert int(bb.slot_active.sum()) == 1
    fourth = bb.step({"C1": (0.4, copy)})
    assert fourth["blocked"] == []
    assert fourth["passed"] == ["C1"]
    assert int(bb.slot_active.sum()) == 2
    assert torch.allclose(bb.slot_vec[0, :64], planted)
    again = bb.step({"C1": (0.4, copy)})
    assert "C1" in again["blocked"]


def test_each_source_keeps_its_own_block_count() -> None:
    """C1 被挡三次，不把 C2 的计数也推到放行。C2 第一次来，仍然被挡。"""
    bb = Blackboard()
    planted = torch.zeros(64)
    planted[0] = 1.0
    bb.slot_active[0] = True
    bb.slot_score[0] = 1.0
    bb.slot_vec[0, :64] = planted
    copy = planted.clone()
    for _ in range(3):
        stats = bb.step({"C1": (0.4, copy)})
        assert stats["blocked"] == ["C1"]
    other = bb.step({"C2": (0.4, copy)})
    assert other["blocked"] == ["C2"]
    assert other["passed"] == []
    assert int(bb.slot_active.sum()) == 1


def test_dark_slot_does_not_set_novelty() -> None:
    """没亮的槽不参与新奇度。哪怕它和候选一样，只要亮着的那条不相似，就不挡。"""
    bb = Blackboard()
    copy = torch.zeros(64)
    copy[0] = 1.0
    other = torch.zeros(64)
    other[1] = 1.0
    bb.slot_vec[0, :64] = copy
    bb.slot_score[0] = 5.0
    bb.slot_active[0] = False
    bb.slot_vec[1, :64] = other
    bb.slot_score[1] = 1.0
    bb.slot_active[1] = True
    assert abs(bb._novelty(copy) - 1.0) < 1e-6
    stats = bb.step({"C1": (0.4, copy.clone())})
    assert stats["blocked"] == []


def test_full_spike_count_scores_eight() -> None:
    """64 维每一维都是 8 次脉冲时，竞标分是 8。这就是 6 步还留得住的那个满分。"""
    assert abs(_score(torch.full((64,), 8.0)) - 8.0) < 1e-5
    assert _score(torch.zeros(64)) == 0.0


def test_zero_pad_to_256_does_not_change_the_bid_score() -> None:
    """竞标分是二范数除以 8。补到 256 维的零不改变这个分。"""
    from s5_arch_blackboard import D_SLOT

    assert D_SLOT == 256
    full = torch.full((64,), 8.0)
    padded = torch.zeros(D_SLOT)
    padded[:64] = full
    assert abs(_score(padded) - 8.0) < 1e-5
    assert abs(_score(padded) - _score(full)) < 1e-5


def test_blackboard_holds_a_full_score_through_six_outer_steps() -> None:
    """黑板上真走衰减，不手算。满分写进去，同一拍先乘 0.9。6 个外层步后仍亮，第 7 步释放。"""
    bb = Blackboard()
    vec = torch.zeros(64)
    vec[0] = 1.0
    bb.step({"C1": (8.0, vec)})
    ticks = 8
    for _ in range(ticks * K_LOOP - 1):
        bb.step({})
    assert bool(bb.slot_active[0])
    assert abs(float(bb.slot_score[0]) - 8.0 * (0.9 ** 48)) < 1e-4
    assert float(bb.slot_score[0]) >= RELEASE_BELOW
    for _ in range(ticks):
        bb.step({})
    assert not bool(bb.slot_active[0])


def test_live_eight_ticks_never_bid_above_eight() -> None:
    """真走 8 拍，每拍都有脉冲。三路竞标分都不超过 8。慢核累计是 7，感觉直达是 4。"""
    bb = Blackboard()
    seen: list[float] = []
    real = bb.step

    def wrapped(candidates):
        for _src, (score, _vec) in candidates.items():
            seen.append(float(score))
        return real(candidates)

    bb.step = wrapped
    out = run_one_sample_tick_loop(
        torch.zeros(1, 64),
        B6FastLayer(),
        B10Readout(),
        bb,
        make_b5_lif(beta=0.9),
        y=None,
        teach=False,
        spikes4_override=torch.ones(8, 1, 64),
    )
    assert len(seen) == 24
    assert max(seen) <= 8.0
    assert abs(_score(out["acc1_spikes"]) - 7.0) < 1e-4
    assert abs(_score(out["c3_cumsum_abs"]) - 4.0) < 1e-4
    assert float(out["acc_f_spikes"].max()) <= 8.0


def test_six_outer_steps_is_the_last_that_holds_a_full_score_slot() -> None:
    """满分槽每拍乘 0.9。走完 6 个外层步仍不低于 0.05，第 7 步掉下去。所以上限是 6。"""
    score_cap = 8.0
    ticks_per_step = 8
    held = score_cap * (DECAY ** (ticks_per_step * K_LOOP))
    released = score_cap * (DECAY ** (ticks_per_step * (K_LOOP + 1)))
    assert K_LOOP == 6
    assert DECAY == 0.9
    assert RELEASE_BELOW == 0.05
    assert held >= RELEASE_BELOW
    assert released < RELEASE_BELOW


def test_full_score_slot_stays_lit_for_six_outer_steps_on_the_board() -> None:
    """黑板上的满分槽每拍乘 0.9。48 拍后仍亮，不低于 0.05。再走 8 拍就空掉。"""
    bb = Blackboard()
    bb.slot_active[0] = True
    bb.slot_score[0] = 8.0
    bb.slot_vec[0, 0] = 1.0
    for _ in range(48):
        bb.step({})
    assert bool(bb.slot_active[0])
    assert float(bb.slot_score[0]) >= 0.05
    for _ in range(8):
        bb.step({})
    assert not bool(bb.slot_active[0])
    assert float(bb.slot_score[0]) == 0.0


def test_online_ce_eight_ticks_do_not_reuse_the_freed_graph() -> None:
    """O8：输入电流带梯度时，8 拍每拍交叉熵并更新，不能在第二拍把已释放的图再反传一次。"""
    torch.manual_seed(0)
    front = torch.nn.Linear(64, 64, bias=False)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = front(torch.randn(1, 64))
    v = v / (v.norm() + 1e-8)
    opt = torch.optim.Adam(b10.parameters(), lr=3e-3)
    before = b10.fc.weight.detach().clone()
    stats = run_one_sample_tick_loop(
        v, b6, b10, bb, lif5, y=3, t_steps=8, teach=True, online_ce=True, online_opt=opt,
    )
    assert stats["acc10_logits"].shape[-1] == 20
    assert not torch.equal(b10.fc.weight, before)


def test_online_ce_steps_once_per_tick_and_cuts_the_membrane() -> None:
    """O8：每一拍立刻 Adam。膜电位切断，下一拍带进来的膜不带上一拍的图。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    opt = torch.optim.Adam(b10.parameters(), lr=3e-3)
    steps = {"n": 0}
    mem_requires: list[bool] = []
    real_step = b10.step
    real_opt = opt.step

    def wrapped_step(r64, mem):
        mem_requires.append(bool(mem.requires_grad))
        return real_step(r64, mem)

    def wrapped_opt(*args, **kwargs):
        steps["n"] += 1
        return real_opt(*args, **kwargs)

    b10.step = wrapped_step
    opt.step = wrapped_opt
    run_one_sample_tick_loop(
        v, b6, b10, bb, lif5, y=3, t_steps=8, teach=True, online_ce=True, online_opt=opt,
    )
    assert steps["n"] == 8
    assert len(mem_requires) == 8
    assert all(flag is False for flag in mem_requires)


def test_online_ce_cuts_accumulated_spikes_before_this_tick() -> None:
    """O8：累计的 20 类脉冲先切断，再加上这一拍，才做交叉熵。"""
    import s5_arch_blackboard as bbmod

    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    opt = torch.optim.Adam(b10.parameters(), lr=3e-3)
    none_sides: list[int] = []
    real = bbmod.F.cross_entropy

    def wrapped(logits, target, *args, **kwargs):
        nxt = () if logits.grad_fn is None else logits.grad_fn.next_functions
        none_sides.append(sum(1 for fn, _idx in nxt if fn is None))
        return real(logits, target, *args, **kwargs)

    bbmod.F.cross_entropy = wrapped
    try:
        run_one_sample_tick_loop(
            v, b6, b10, bb, lif5, y=3, t_steps=8, teach=True, online_ce=True, online_opt=opt,
        )
    finally:
        bbmod.F.cross_entropy = real
    assert len(none_sides) == 8
    assert all(n >= 1 for n in none_sides)


def test_online_ce_forwards_the_weights_just_updated() -> None:
    """O8：每一拍从当前权重重算前向。下一拍看见的是上一拍 Adam 刚改过的读出。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    opt = torch.optim.Adam(b10.parameters(), lr=3e-3)
    seen: list[torch.Tensor] = []
    real_step = b10.step

    def wrapped(r64, mem):
        seen.append(b10.fc.weight.detach().clone())
        return real_step(r64, mem)

    b10.step = wrapped
    run_one_sample_tick_loop(
        v, b6, b10, bb, lif5, y=3, t_steps=8, teach=True, online_ce=True, online_opt=opt,
    )
    assert len(seen) == 8
    assert any(not torch.equal(seen[i], seen[i + 1]) for i in range(7))


def test_online_ce_uses_the_correct_class() -> None:
    """O8：每一拍对正确类做交叉熵，不是对这一拍答出来的类。"""
    import s5_arch_blackboard as bbmod

    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    opt = torch.optim.Adam(b10.parameters(), lr=3e-3)
    targets: list[int] = []
    real = bbmod.F.cross_entropy

    def wrapped(logits, target, *args, **kwargs):
        targets.append(int(target.reshape(-1)[0].item()))
        return real(logits, target, *args, **kwargs)

    bbmod.F.cross_entropy = wrapped
    try:
        run_one_sample_tick_loop(
            v, b6, b10, bb, lif5, y=7, t_steps=8, teach=True, online_ce=True, online_opt=opt,
        )
    finally:
        bbmod.F.cross_entropy = real
    assert targets == [7] * 8


def test_fast_layer_updates_on_every_sensory_tick() -> None:
    """快层在每个感官拍上改，不是一句结束才改一次。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    bb = Blackboard()
    lif5 = _fresh_lif5()
    v = torch.randn(1, 64)
    v = v / v.norm()
    calls = {"n": 0}
    real = b6.local_update

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    b6.local_update = wrapped
    run_one_sample_tick_loop(
        v, b6, b10, bb, lif5, y=3, t_steps=8, teach=True,
    )
    assert calls["n"] == 8


def test_sensory_loop_defaults_to_eight_ticks() -> None:
    """一个外层步是 8 拍。不另传拍数时，快层仍改 8 次。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    calls = {"n": 0}
    real = b6.local_update

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    b6.local_update = wrapped
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_one_sample_tick_loop(
        v, b6, B10Readout(), Blackboard(), _fresh_lif5(), y=3, teach=True,
    )
    assert calls["n"] == 8


def test_eligibility_outer_product_uses_the_slow_spike_not_the_broadcast() -> None:
    """记分表的前一层是慢核这一拍的脉冲。黑板广播只加进电流，不进外积。"""
    b6 = B6FastLayer()
    bb = Blackboard()
    slot = torch.zeros(64)
    slot[7] = 1.0
    bb.slot_vec[0, :64] = slot
    bb.slot_score[0] = 1.0
    bb.slot_active[0] = True
    slow = torch.zeros(1, 64)
    slow[0, 3] = 1.0

    class _FixedSlow:
        def init_leaky(self):
            return torch.zeros(1, 64)

        def __call__(self, x4, mem):
            return slow, mem

    seen_pre: list[torch.Tensor] = []
    seen_fb: list[torch.Tensor] = []
    real_step = b6.step
    real_upd = b6.local_update

    def wrapped_step(s1, fb, mem_f):
        seen_fb.append(fb.detach().clone())
        return real_step(s1, fb, mem_f)

    def wrapped_upd(s1, mem_f, e, m_t):
        seen_pre.append(s1.detach().clone())
        return real_upd(s1, mem_f, e, m_t)

    b6.step = wrapped_step
    b6.local_update = wrapped_upd
    v = torch.zeros(1, 64)
    v[0, 0] = 1.0
    run_one_sample_tick_loop(
        v, b6, B10Readout(), bb, _FixedSlow(), y=0, t_steps=2, teach=True,
    )
    assert len(seen_pre) == 2
    assert len(seen_fb) == 2
    assert torch.equal(seen_fb[0], torch.zeros(64))
    assert float(seen_fb[1].abs().sum()) > 0.0
    assert torch.allclose(seen_pre[0], slow)
    assert torch.allclose(seen_pre[1], slow)
    assert not torch.allclose(seen_pre[1].squeeze(0), seen_fb[1])


def test_isolate_b10_input_default_is_off_and_forward_identical() -> None:
    """隔离 B10 输入这个开关默认关；且 detach 不改前向数值，开/关的 acc10 逐值相同。

    这是核心模块的回归不变式：默认路径行为不变，隔离开关只切反传、不改前向。
    """
    import inspect

    sig = inspect.signature(run_one_sample_tick_loop)
    assert sig.parameters["isolate_b10_input"].default is False

    torch.manual_seed(11)
    b6a, b10a = B6FastLayer(), B10Readout()
    torch.manual_seed(11)
    b6b, b10b = B6FastLayer(), B10Readout()
    v = torch.randn(1, 64)
    v = v / v.norm()
    off = run_one_sample_tick_loop(
        v, b6a, b10a, Blackboard(), _fresh_lif5(), y=3, t_steps=8, teach=True,
    )
    on = run_one_sample_tick_loop(
        v, b6b, b10b, Blackboard(), _fresh_lif5(), y=3, t_steps=8, teach=True,
        isolate_b10_input=True,
    )
    assert torch.allclose(off["acc10_logits"], on["acc10_logits"])


def main() -> int:
    test_online_ce_eight_ticks_do_not_reuse_the_freed_graph()
    test_online_ce_steps_once_per_tick_and_cuts_the_membrane()
    test_online_ce_cuts_accumulated_spikes_before_this_tick()
    test_online_ce_forwards_the_weights_just_updated()
    test_online_ce_uses_the_correct_class()
    test_fast_layer_updates_on_every_sensory_tick()
    test_sensory_loop_defaults_to_eight_ticks()
    test_eligibility_outer_product_uses_the_slow_spike_not_the_broadcast()
    test_blackboard_never_exceeds_capacity()
    test_board_stores_thirty_two_slots()
    test_ng_live_gate_block_rate_in_open_interval()
    test_block_rate_is_blocked_candidates_over_all_candidates()
    test_replacements_happen_across_samples()
    test_wf_changes_after_teaching()
    test_fast_trace_carries_to_the_next_outer_step_and_stays_on_exam()
    test_exam_mode_does_not_move_wf()
    test_t_info_full_pipeline_changes_with_true_time_reversal()
    test_logits_shape()
    test_build_candidates_c3_uses_cumulative_not_instantaneous()
    test_three_candidates_keep_their_own_counts()
    test_c1_is_the_running_slow_core_spike_count()
    test_c2_is_the_running_fast_layer_spike_count()
    test_c3_is_the_running_time_weighted_injection()
    test_c3_adds_the_absolute_injection()
    test_third_factor_signed_pulls_in_both_directions()
    test_third_factor_is_twice_the_probability_minus_one()
    test_softmax_over_twenty_classes_sums_to_one()
    test_exam_third_factor_is_zero_even_with_a_label()
    test_fast_layer_updates_once_per_sensory_tick()
    test_fast_update_uses_this_ticks_membrane()
    test_each_tick_m_uses_the_counts_so_far()
    test_c3_cumsum_is_not_constant_across_different_inputs()
    test_local_update_eligibility_trace_matches_forward_index_convention()
    test_eligibility_keeps_eight_tenths_then_steps_two_hundredths()
    test_b10_freeze_fc_rows_blocks_grad_on_frozen_rows()
    test_frozen_rows_still_move_until_adam_moments_cleared()
    test_frozen_class_bias_moments_are_cleared_too()
    test_wf_survives_state_dict()
    test_novelty_floor_passes_source_every_fourth_tick()
    test_sleep_log_skips_slots_released_the_same_tick()
    test_forward_does_not_read_the_write_log()
    test_fast_layer_fires_from_the_previous_broadcast()
    test_broadcast_reaches_the_fast_layer_on_the_next_tick()
    test_slow_core_does_not_read_the_broadcast()
    test_new_write_decays_in_the_same_tick()
    test_slot_decays_and_releases_below_threshold()
    test_only_lit_slots_decay_and_exact_release_line_stays()
    test_wf_update_clips_to_plus_minus_one()
    test_eligibility_trace_stays_above_one_when_the_weight_clips()
    test_broadcast_is_score_weighted_front_64()
    test_written_slot_keeps_the_tail_at_zero()
    test_written_candidate_is_zero_padded_past_64()
    test_three_candidates_are_each_zero_padded_to_256()
    test_empty_slot_fills_before_any_replacement()
    test_higher_score_is_written_before_the_lower_one()
    test_full_board_replaces_only_a_strictly_lower_slot()
    test_full_board_writes_the_higher_score_onto_the_lowest_slot()
    test_sensory_direct_weights_early_injection_more()
    test_fast_layer_reads_slow_core_spikes_not_raw_injection()
    test_fast_layer_adds_slow_spikes_and_the_previous_broadcast()
    test_readout_stays_silent_when_current_equals_one()
    test_readout_carries_membrane_across_the_eight_ticks()
    test_class_score_is_the_eight_tick_spike_count()
    test_readout_weight_is_twenty_by_sixty_four()
    test_eight_ticks_do_not_depend_on_the_sentence()
    test_eight_ticks_keep_the_same_sentence()
    test_empty_board_novelty_is_one_and_admits()
    test_higher_score_takes_the_earlier_empty_slot()
    test_novelty_just_below_threshold_is_blocked_and_just_above_enters()
    test_novelty_equal_to_the_line_is_admitted()
    test_copy_of_one_lit_slot_is_blocked()
    test_blocked_source_passes_on_the_fourth_tick()
    test_each_source_keeps_its_own_block_count()
    test_dark_slot_does_not_set_novelty()
    test_full_spike_count_scores_eight()
    test_zero_pad_to_256_does_not_change_the_bid_score()
    test_blackboard_holds_a_full_score_through_six_outer_steps()
    test_live_eight_ticks_never_bid_above_eight()
    test_six_outer_steps_is_the_last_that_holds_a_full_score_slot()
    test_full_score_slot_stays_lit_for_six_outer_steps_on_the_board()
    test_isolate_b10_input_default_is_off_and_forward_identical()
    print("PASS test_s5_arch_blackboard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
