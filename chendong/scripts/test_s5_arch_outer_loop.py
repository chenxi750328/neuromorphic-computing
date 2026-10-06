"""B14+B15 外层循环测试：形状/门控/停机机制基础正确性 + LOOP-LIVE 全四条判据。

(a)(b)(c) 用纯前向随机样本核；(d)（Wp/Wg/Wh 相对初值真的变了）走正文那条更新：
字突触、读出、Wp、Wh 共用一个 Adam；停机教师是「该停还是不该停」，不是连续的相似度。
Wg 走快层同拍局部规则。
黑板每句独立重开，Wp/Wg/Wh/B10 跨句子持久（同 FAST-LIVE 的架构点）。
"""
from __future__ import annotations

import sys

import torch

from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_outer_loop import (
    B14Proposition,
    B15OuterLoop,
    halt_target,
    halt_target_from_cosine,
    prop_gate,
    run_outer_loop,
    select_live_new_slot,
    wh_cap_bce,
)
from s5_b4_latency import make_b5_lif


def test_b14_propose_shape_and_l2norm() -> None:
    torch.manual_seed(0)
    b14 = B14Proposition()
    slot = torch.randn(64)
    cand = b14.propose(slot)
    assert cand.shape == (64,)
    assert abs(float(cand.norm()) - 1.0) < 1e-4 or float(cand.norm()) == 0.0


def test_proposition_is_eight_ticks_of_spikes_not_the_linear_output() -> None:
    """命题是 Wp 之后 8 拍的脉冲计数，再做长度归一。不是把线性输出直接归一。"""
    b14 = B14Proposition()
    slot = torch.zeros(64)
    slot[0] = 1.5
    slot[1] = 3.0
    current = b14.Wp(slot.unsqueeze(0))
    mem = b14.lif_p.init_leaky()
    acc = torch.zeros(1, 64)
    for _ in range(b14.t_steps):
        spk, mem = b14.lif_p(current, mem)
        acc = acc + spk
    assert int(b14.t_steps) == 8
    assert float(acc.sum()) > 0
    expect = (acc / acc.norm()).squeeze(0)
    linear = current.squeeze(0)
    linear = linear / linear.norm()
    cand = b14.propose(slot)
    assert torch.allclose(cand, expect, atol=1e-5)
    assert not torch.allclose(cand, linear, atol=1e-3)


def test_zero_spike_count_stays_zero_when_normalized() -> None:
    """脉冲计数是 0 时不再做除法。命题保持 0，不是 nan。"""
    b14 = B14Proposition()
    cand = b14.propose(torch.zeros(64))
    assert cand.shape == (64,)
    assert torch.equal(cand, torch.zeros(64))
    assert torch.isfinite(cand).all()


def test_proposition_current_is_the_slot_times_wp() -> None:
    """命题先乘 Wp。槽在第 0 维，Wp 把它送到第 1 维，脉冲就出现在第 1 维。"""
    b14 = B14Proposition()
    with torch.no_grad():
        b14.Wp.weight.zero_()
        b14.Wp.weight[1, 0] = 2.0
    slot = torch.zeros(64)
    slot[0] = 1.5
    cand = b14.propose(slot)
    assert float(cand[1]) > 0.0
    assert float(cand[0]) == 0.0
    assert abs(float(cand.norm()) - 1.0) < 1e-5


def test_prop_gate_identical_vectors_never_pass() -> None:
    v = torch.randn(64)
    v = v / v.norm()
    pg1, pg2, nov1, nov2 = prop_gate(v, v, v)
    assert pg1 is False and pg2 is False
    # 同向量余弦在浮点里不是精确 1，novelty 会有 ~1e-7 的残差（可能为负），用容差比 0。
    assert abs(nov1) < 1e-5 and abs(nov2) < 1e-5


def test_b15_mix_initial_bias_near_half() -> None:
    """初值标定：恒定输入下 g ≈ 0.5（8拍发4个/8=0.5），对应「等权混合」起点。"""
    torch.manual_seed(1)
    b15 = B15OuterLoop()
    q = torch.zeros(64)
    p = torch.ones(64)
    q_next, g_k = b15.mix(q, p)
    assert g_k.shape == (64,)
    assert torch.equal(g_k, torch.full((64,), 0.5))
    raw = (1.0 - g_k) * q + g_k * p
    assert torch.allclose(q_next, raw / raw.norm())


def test_mix_reads_premise_then_proposition() -> None:
    """混合门的 128 维是前提在前、命题在后。第 0 列读到前提，第 64 列读到命题。"""
    b15 = B15OuterLoop()
    with torch.no_grad():
        b15.Wg.weight.zero_()
        b15.Wg.weight[0, 0] = 1.0
        b15.Wg.weight[1, 64] = 1.0
        b15.g_bias.zero_()
    seen: dict[str, torch.Tensor] = {}
    real = b15.lif_g.forward

    def wrapped(cur, mem):
        seen.setdefault("cur", cur.detach().clone())
        return real(cur, mem)

    b15.lif_g.forward = wrapped
    q = torch.zeros(64)
    p = torch.zeros(64)
    q[0] = 3.0
    p[0] = 5.0
    b15.mix(q, p)
    cur = seen["cur"].view(-1)
    assert float(cur[0]) == 3.0
    assert float(cur[1]) == 5.0


def test_mix_uses_each_dimension_rate_then_normalizes() -> None:
    """每一维用自己的发放率混合，再做长度归一。全取命题的维不再留前提。"""
    b15 = B15OuterLoop()
    with torch.no_grad():
        b15.g_bias[0] = 2.0
        b15.g_bias[1] = -10.0
    q = torch.ones(64)
    p = torch.zeros(64)
    p[0] = 4.0
    q_next, g_k = b15.mix(q, p, update=False)
    assert float(g_k[0]) == 1.0
    assert float(g_k[1]) == 0.0
    assert torch.equal(g_k[2:], torch.full((62,), 0.5))
    raw = (1.0 - g_k) * q + g_k * p
    assert abs(float(raw[0]) - 4.0) < 1e-5
    assert abs(float(raw[1]) - 1.0) < 1e-5
    assert torch.allclose(q_next, raw / raw.norm())
    assert not torch.isnan(q_next).any()
    zero, _ = b15.mix(torch.zeros(64), torch.zeros(64), update=False)
    assert torch.equal(zero, torch.zeros(64))


def test_readout_and_halt_leak_is_point_nine() -> None:
    """读出和停机的泄漏系数是 0.9，和慢核、快层、命题层、混合门一样。"""
    assert abs(float(B10Readout().lif.beta) - 0.9) < 1e-5
    assert abs(float(B15OuterLoop().lif_h.beta) - 0.9) < 1e-5
    assert abs(float(B15OuterLoop().lif_g.beta) - 0.9) < 1e-5
    assert abs(float(B14Proposition().lif_p.beta) - 0.9) < 1e-5
    assert abs(float(B6FastLayer().lif_f.beta) - 0.9) < 1e-5
    assert abs(float(make_b5_lif().beta) - 0.9) < 1e-5


def test_membrane_keeps_nine_tenths_then_adds_the_input() -> None:
    """没发放时，膜电位留下旧值的 0.9，再加上这一拍的输入。六处都这样。"""

    def two_steps(lif, width: int) -> None:
        mem = lif.init_leaky()
        spk, mem = lif(torch.full((1, width), 0.4), mem)
        assert float(spk.abs().sum()) == 0.0
        assert torch.allclose(mem, torch.full((1, width), 0.4), atol=1e-5)
        spk, mem = lif(torch.zeros(1, width), mem)
        assert float(spk.abs().sum()) == 0.0
        assert torch.allclose(mem, torch.full((1, width), 0.36), atol=1e-5)

    two_steps(make_b5_lif(beta=0.9), 64)
    two_steps(B6FastLayer().lif_f, 64)
    two_steps(B14Proposition().lif_p, 64)
    two_steps(B15OuterLoop().lif_g, 64)
    two_steps(B15OuterLoop().lif_h, 1)
    two_steps(B10Readout().lif, 20)


def test_spike_subtracts_the_threshold_on_the_next_tick() -> None:
    """发出的这一拍，膜电位先留着。下一拍输入为 0 时，减去阈值。"""

    def check(lif) -> None:
        threshold = float(lif.threshold)
        mem = lif.init_leaky()
        spk, mem = lif(torch.tensor([[1.5]]), mem)
        assert float(spk) == 1.0
        assert abs(float(mem) - 1.5) < 1e-5
        spk, mem = lif(torch.tensor([[0.0]]), mem)
        assert float(spk) == 0.0
        expect = 0.9 * 1.5 - threshold
        assert abs(float(mem) - expect) < 1e-4

    check(make_b5_lif(beta=0.9))
    check(B6FastLayer().lif_f)
    check(B14Proposition().lif_p)
    check(B15OuterLoop().lif_g)
    check(B15OuterLoop().lif_h)
    check(B10Readout().lif)


def test_b15_halt_initial_bias_near_quarter() -> None:
    torch.manual_seed(2)
    b15 = B15OuterLoop()
    h = torch.zeros(8)
    halt_k = b15.halt(h)
    assert halt_k == 0.25  # 8 拍恰好发 2 个；0.125 是落在台阶下面
    assert halt_k < 0.5, "初始应倾向继续想（halt_k < 0.5）"


def test_calibration_constants_stay_out_of_adam() -> None:
    """混合门和停机各有一个不训练的常数。64 维里每个相同。Adam 看不见，走一步还是原数。"""
    b15 = B15OuterLoop()
    names = [name for name, _ in b15.named_parameters()]
    assert "Wh.bias" in names
    assert "g_bias" not in names and "h_bias" not in names
    assert not b15.g_bias.requires_grad and not b15.h_bias.requires_grad
    assert torch.equal(b15.g_bias, torch.full((64,), float(b15.g_bias[0])))
    g0 = b15.g_bias.clone()
    h0 = b15.h_bias.clone()
    opt = torch.optim.Adam(list(b15.parameters()), lr=1.0)
    for param in b15.parameters():
        param.grad = torch.ones_like(param)
    opt.step()
    assert torch.equal(b15.g_bias, g0)
    assert torch.equal(b15.h_bias, h0)
    assert not torch.equal(b15.Wh.bias, torch.zeros_like(b15.Wh.bias))


def test_halt_score_is_the_spike_count_over_eight() -> None:
    """停机分是 8 拍发放数除以 8。偏置清掉是 0。偏置大到每拍都发，是 1。"""
    b15 = B15OuterLoop()
    with torch.no_grad():
        b15.Wh.weight.zero_()
        b15.Wh.bias.zero_()
        b15.h_bias.zero_()
    assert b15.halt(torch.zeros(8)) == 0.0
    with torch.no_grad():
        b15.h_bias.fill_(2.0)
    assert b15.halt(torch.zeros(8)) == 1.0


def _fresh_pieces(seed: int):
    torch.manual_seed(seed)
    b6 = B6FastLayer()
    b10 = B10Readout()
    b14 = B14Proposition()
    b15 = B15OuterLoop()
    bb = Blackboard()
    return b6, b10, b14, b15, bb


def test_outer_loop_runs_and_stays_within_k_loop() -> None:
    b6, b10, b14, b15, bb = _fresh_pieces(3)
    v = torch.randn(1, 64)
    v = v / v.norm()
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb, y=5, teach=False, k_loop=6
    )
    assert 1 <= out["k_stop"] <= 6
    assert out["stop_reason"] in ("H1", "H2", "H3")


def test_loop_live_abc_across_samples() -> None:
    """LOOP-LIVE (a)(b)(c) 雏形：多样本跑一批，看 k_stop 分布是否塌缩、是否全靠安全帽。"""
    k_stops = []
    for seed in range(10):
        b6, b10, b14, b15, bb = _fresh_pieces(seed)
        torch.manual_seed(seed + 1000)
        v = torch.randn(1, 64)
        v = v / v.norm()
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb, y=seed % 20, teach=False, k_loop=6
        )
        k_stops.append((out["k_stop"], out["stop_reason"]))

    distinct_k = len({k for k, _ in k_stops})
    non_hat = [k for k, r in k_stops if r in ("H1", "H2") and k < 6]
    multi_step = [k for k, _ in k_stops if k >= 2]

    print("k_stops:", k_stops)
    # (a) 分布不塌
    assert distinct_k >= 2, f"LOOP-LIVE(a)未过：k_stop 分布塌缩，distinct={distinct_k}"
    # (b) 不靠帽子收
    assert len(non_hat) >= 1, "LOOP-LIVE(b)未过：没有样本在安全帽之前由H1/H2停下"
    # (c) 不是一步了事
    assert len(multi_step) >= 1, "LOOP-LIVE(c)未过：没有样本走了多于1步"


def test_loop_live_d_wp_wg_wh_all_change_after_training() -> None:
    """LOOP-LIVE (d)：教学后 Wp、Wg、Wh 都要离开初值。
    字突触、读出、Wp、Wh 共用一个 Adam。停机教师是该停还是不该停。
    Wg 用和快层同一套局部规则。
    """
    import torch.optim as optim

    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab
    from chendong_exam_facts import _facts

    torch.manual_seed(9)
    rows = _facts()[:6]
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()

    wp_init = b14.Wp.weight.clone()
    wg_init = b15.Wg.weight.clone()
    wh_init = b15.Wh.weight.clone()

    opt = optim.Adam(
        list(stage1.syn.parameters())
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters()),
        lr=3e-3,
        weight_decay=0.0,
    )

    device = torch.device("cpu")
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        run_outer_loop(
            v,
            b6,
            b10,
            b14,
            b15,
            lambda: make_b5_lif(beta=0.9),
            bb,
            y=int(rec["label"]),
            teach=True,
            k_loop=6,
            train_wp_opt=opt,
            train_wh_opt=opt,
            update_wg=True,
            wh_cap_supervise=True,
        )

    wp_changed = float((b14.Wp.weight - wp_init).norm())
    wg_changed = float((b15.Wg.weight - wg_init).norm())
    wh_changed = float((b15.Wh.weight - wh_init).norm())
    assert wp_changed > 0.0, "LOOP-LIVE(d) 未过：Wp 未变"
    assert wg_changed > 0.0, "LOOP-LIVE(d) 未过：Wg 未变"
    assert wh_changed > 0.0, "LOOP-LIVE(d) 未过：Wh 未变"


def test_loop_live_d_wg_changes_on_answer_head_path() -> None:
    """LOOP-LIVE (d) 在**目标网实际走的 answer_head 路径**上也要成立。

    上面那条用例走的是 `y=label` 的 20 类路径（每一拍 m 都非零）。
    但 `chendong_n0_full_arch_train.py` 一律建 `AnswerReadout`，走的是
    「答案串」路径：`m_t` 只在 `t < answer_supervise`（答案长度，通常 < 8）
    的那几拍非零，之后补位的拍一律置 0。若 Wg 取的是**最后一拍**的 m，
    它就恒为 0 → Wg 恒不更新 → LOOP-LIVE(d) 结构性不可能过（门永远拒发）。
    本用例先在 answer_head 路径上把这条钉住。
    """
    import torch.optim as optim

    from s5_arch_stage1 import ArchStage1
    from s5_answer import AnswerReadout, answer_symbols
    from s5_vocab import build_vocab
    from chendong_exam_facts import _facts

    torch.manual_seed(9)
    rows = _facts()[:6]
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    head = AnswerReadout(answer_symbols(rows))

    wg_init = b15.Wg.weight.clone()
    opt = optim.Adam(
        list(stage1.syn.parameters())
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters())
        + list(head.parameters()),
        lr=3e-3,
        weight_decay=0.0,
    )
    device = torch.device("cpu")
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        run_outer_loop(
            v,
            b6,
            b10,
            b14,
            b15,
            lambda: make_b5_lif(beta=0.9),
            bb,
            y=None,
            teach=True,
            k_loop=6,
            train_wp_opt=opt,
            train_wh_opt=opt,
            update_wg=True,
            wh_cap_supervise=True,
            answer_head=head,
            answer_text=rec["answer"],
        )

    wg_changed = float((b15.Wg.weight - wg_init).norm())
    assert wg_changed > 0.0, (
        "LOOP-LIVE(d) 在 answer_head 路径未过：Wg 未变（m 取的是补位拍的 0）"
    )


def test_run_outer_loop_write_log_passthrough() -> None:
    """run_outer_loop 必须把 write_log 透传进 run_one_sample_tick_loop，
    使外层调用方能收集本条样本全部外层步的黑板写日志，供阶段末睡眠回灌用
    （§7.5）。之前版本未透传，本测试先红后绿，把这块补上。
    """
    b6, b10, b14, b15, bb = _fresh_pieces(4)
    v = torch.randn(1, 64)
    v = v / v.norm()
    write_log: list[dict] = []
    run_outer_loop(
        v,
        b6,
        b10,
        b14,
        b15,
        lambda: make_b5_lif(beta=0.9),
        bb,
        y=7,
        teach=True,
        k_loop=6,
        write_log=write_log,
    )
    assert len(write_log) > 0, "write_log 未透传：外层循环跑完后应留下至少一条写日志"
    for entry in write_log:
        assert entry["vec64"].shape == (64,)
        assert "score" in entry and "logits_at_broadcast" in entry


def test_run_outer_loop_ewc_penalty_pulls_gradient_toward_theta_star() -> None:
    """run_outer_loop 的 ewc 参数：CE loss 加上 λ·Σ fisher·(θ-θ*)²。检查反传后
    梯度方向（不做完整 optimizer.step()，避免 lr/λ 数值搭配导致 SGD 越过
    theta_star 反而变远——那是步长选择问题，不是本测试要核的东西）：
    fisher 全 1、λ 取到远大于 CE 梯度量级，此时 grad ≈ 2λ(θ-θ*)，跟 (θ-θ*)
    同向，说明梯度下降一步（-lr·grad）确实会把参数往 theta_star 拉。
    """
    torch.manual_seed(11)
    b6, b10, b14, b15, bb = _fresh_pieces(11)
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab
    from chendong_exam_facts import _facts

    rows = _facts()[:1]
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)

    named = {f"b10.{n}": p for n, p in b10.named_parameters()}
    theta_star = {n: p.detach().clone() - 1.0 for n, p in named.items()}  # 故意偏移
    fisher = {n: torch.ones_like(p) for n, p in named.items()}

    opt_wp = torch.optim.SGD(list(named.values()), lr=1e-6)  # 只为拿 .grad，不看 step 后效果

    device = torch.device("cpu")
    v = stage1._b1a_b2a_b3(rows[0]["teach"], device)

    # run_outer_loop 内部会真的调 opt_wp.step()（就地改 p），所以要在调用前先存一份
    # p_before：.grad 记的是 backward 那一刻（p 还是 p_before）算出来的梯度，
    # dot 要用 p_before，不能用 step() 之后已经变过的 p，否则测的是 step 后效果
    # 而不是梯度方向本身（这也是上一版失败的原因：lr=1e-6 配 λ=1e6 时 step 幅度
    # 其实不小，读 step 后的 p 会把"越过 theta_star"误判成"梯度方向错"）。
    p_before = {n: p.detach().clone() for n, p in named.items()}

    run_outer_loop(
        v,
        b6,
        b10,
        b14,
        b15,
        lambda: make_b5_lif(beta=0.9),
        bb,
        y=int(rows[0]["label"]),
        teach=True,
        k_loop=6,
        train_wp_opt=opt_wp,
        ewc={"fisher": fisher, "theta_star": theta_star, "lambda": 1.0e6, "named_params": named},
    )

    dots = [
        float((p.grad.detach() * (p_before[n] - theta_star[n])).sum())
        for n, p in named.items()
        if p.grad is not None
    ]
    assert dots, "没有拿到任一冻结参数的梯度，EWC 分支可能没跑到"
    assert all(d > 0.0 for d in dots), (
        "grad 应与 (θ-θ*) 同向（λ 远大于 CE 项时），说明梯度下降会把参数拉回 "
        f"theta_star；实测 dots={dots}"
    )


def test_ewc_penalty_is_one_hundred_times_the_squared_gap() -> None:
    """加进去的是 100 乘 Fisher 乘差距的平方。每一项梯度因此多 200 倍的差距。"""
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])

    def once(with_ewc: bool) -> torch.Tensor:
        torch.manual_seed(0)
        stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
        torch.manual_seed(0)
        b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
        opt = torch.optim.SGD(list(b10.parameters()), lr=0.0)
        seen: dict[str, torch.Tensor] = {}
        handle = b10.fc.weight.register_hook(
            lambda g: seen.setdefault("g", g.detach().clone())
        )
        v = stage1._b1a_b2a_b3(rows[0]["teach"], torch.device("cpu"))
        ewc = None
        if with_ewc:
            weight = b10.fc.weight
            ewc = {
                "fisher": {"w": torch.ones_like(weight)},
                "theta_star": {"w": weight.detach() - 1.0},
                "lambda": 100.0,
                "named_params": {"w": weight},
            }
        run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=int(rows[0]["label"]), teach=True, k_loop=6, train_wp_opt=opt, ewc=ewc,
        )
        handle.remove()
        return seen["g"]

    plain = once(False)
    penalized = once(True)
    assert torch.allclose(penalized - plain, torch.full_like(plain, 200.0), atol=1e-3)


def test_mix_gate_weight_matches_eligibility_shape() -> None:
    """混合门按后突触×前突触存放，和资格迹同为 [64, 128]，局部规则才能逐项相加。"""
    b15 = B15OuterLoop()
    assert tuple(b15.Wg.weight.shape) == (64, 128)
    assert tuple(b15.e_g.shape) == (64, 128)


def test_old_checkpoint_missing_eg_loads_as_zeros() -> None:
    """旧检查点没有混合门资格迹时按零载入，混合门权重保持原样。"""
    b15 = B15OuterLoop()
    with torch.no_grad():
        b15.Wg.weight.add_(0.1)
    old = {k: v.clone() for k, v in b15.state_dict().items() if k != "e_g"}
    fresh = B15OuterLoop()
    fresh.load_state_dict(old)
    assert torch.equal(fresh.e_g, torch.zeros_like(fresh.e_g))
    assert torch.equal(fresh.Wg.weight, b15.Wg.weight)


def test_eg_survives_state_dict() -> None:
    """Wg 的资格迹必须进 state_dict。否则第二进程从 0 重积，和一次跑完不是同一条更新。"""
    b15 = B15OuterLoop()
    b15.e_g.add_(0.3)
    fresh = B15OuterLoop()
    fresh.load_state_dict(b15.state_dict())
    assert "e_g" in b15.state_dict()
    assert torch.allclose(fresh.e_g, b15.e_g)


def test_eg_after_mix_update_roundtrips() -> None:
    """改过混合门之后，资格迹仍在检查点里。赋值更新不能把它从缓冲里弄丢。"""
    torch.manual_seed(0)
    b15 = B15OuterLoop()
    q = torch.randn(64)
    p = torch.randn(64)
    b15.mix(q, p, m_t=1.0, update=True)
    assert float(b15.e_g.norm()) > 0
    assert "e_g" in b15.state_dict()
    fresh = B15OuterLoop()
    fresh.load_state_dict(b15.state_dict())
    assert torch.allclose(fresh.e_g, b15.e_g)


def test_reinject_keeps_one_step_of_gradient() -> None:
    """回注截断到一步：下一步能更新这一步的命题，不能再穿到再上一步。"""
    torch.manual_seed(1)
    b15 = B15OuterLoop()
    q0 = torch.randn(64, requires_grad=True)
    p1 = torch.randn(64, requires_grad=True)
    p2 = torch.randn(64, requires_grad=True)
    q1, _ = b15.mix(q0.detach(), p1, update=False)
    q2, _ = b15.mix(q1.detach(), p2, update=False)
    q2.sum().backward()
    assert p2.grad is not None and float(p2.grad.abs().sum()) > 0
    assert p1.grad is None
    assert q0.grad is None


def test_wh_cap_supervise_only_moves_wh() -> None:
    """教学额外那一遍的损失只进停机突触。

    正式训练把这份损失和主交叉熵加在一起，用同一个 Adam 走一步。
    只把 Wh 放进优化器，命题突触就算带着梯度也不会被改到，查不出来。
    这里直接看反传：读出、命题突触、混合门和输入电流都没有梯度，停机有。
    教师是 1−cos≤0.15，不是余弦本身。
    """
    assert halt_target(1.0) == 0.0
    assert halt_target(0.15) == 1.0
    assert halt_target(0.16) == 0.0
    assert halt_target_from_cosine(0.85) == 1.0
    assert halt_target_from_cosine(0.8499) == 0.0

    torch.manual_seed(3)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    wf0, wg0, wp0 = b6.Wf.clone(), b15.Wg.weight.clone(), b14.Wp.weight.clone()
    b10w0, b10b0 = b10.fc.weight.clone(), b10.fc.bias.clone()
    wh0 = b15.Wh.weight.clone()
    v = torch.randn(1, 64)
    v = v / v.norm()
    v = v.detach().requires_grad_(True)
    loss = wh_cap_bce(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9))
    assert loss is not None
    loss.backward()

    def _quiet(param: torch.Tensor) -> bool:
        return param.grad is None or float(param.grad.abs().sum()) == 0.0

    assert v.grad is None or float(v.grad.abs().sum()) == 0.0
    assert _quiet(b10.fc.weight) and _quiet(b10.fc.bias)
    assert _quiet(b14.Wp.weight)
    assert _quiet(b15.Wg.weight)
    assert b15.Wh.weight.grad is not None and float(b15.Wh.weight.grad.abs().sum()) > 0.0
    opt = torch.optim.Adam(
        list(b10.parameters()) + list(b14.parameters()) + list(b15.parameters()),
        lr=3e-3,
    )
    opt.step()
    assert torch.equal(b6.Wf, wf0)
    assert torch.equal(b15.Wg.weight, wg0)
    assert torch.equal(b14.Wp.weight, wp0)
    assert torch.equal(b10.fc.weight, b10w0)
    assert torch.equal(b10.fc.bias, b10b0)
    assert not torch.equal(b15.Wh.weight, wh0)


def test_wg_update_clips_to_plus_minus_one() -> None:
    """混合门突触和快层同一套裁剪：更新冲过 ±1 时停在边界上。"""
    b15 = B15OuterLoop()
    q = torch.ones(64)
    p = torch.ones(64)
    b15.e_g.fill_(1000)
    b15.Wg.weight.data.fill_(0.5)
    b15.mix(q, p, m_t=1.0, update=True)
    assert torch.allclose(b15.Wg.weight, torch.ones_like(b15.Wg.weight))
    b15.e_g.fill_(1000)
    b15.Wg.weight.data.fill_(-0.5)
    b15.mix(q, p, m_t=-1.0, update=True)
    assert torch.allclose(b15.Wg.weight, -torch.ones_like(b15.Wg.weight))


def test_mix_trace_stays_above_one_when_the_weight_clips() -> None:
    """混合门记分表可以大于 1。Wg 顶到 1 时，记分表仍大于 1。"""
    b15 = B15OuterLoop()
    q = torch.ones(64)
    p = torch.ones(64)
    b15.e_g.fill_(1000)
    b15.Wg.weight.data.fill_(0.5)
    b15.mix(q, p, m_t=1.0, update=True)
    assert float(b15.e_g.min()) > 1.0
    assert torch.allclose(b15.Wg.weight, torch.ones_like(b15.Wg.weight))


def test_mix_trace_keeps_eight_tenths_then_steps_two_hundredths() -> None:
    """混合门记分表也留下 0.8，再按 0.02 乘 m 改 Wg。配对仍是这一步结束时的膜电位。"""
    from s5_arch_blackboard import CLIP_FAST, ETA_FAST, GAMMA_ELIGIBILITY

    b15 = B15OuterLoop()
    b15.Wg.weight.data.zero_()
    b15.e_g.fill_(0.25)
    e0 = b15.e_g.detach().clone()
    q = torch.zeros(64)
    p = torch.zeros(64)
    q[0] = 1.0
    p[1] = 1.0
    cur = b15.g_bias.unsqueeze(0)
    mem = b15.lif_g.init_leaky()
    for _ in range(b15.t_steps):
        _, mem = b15.lif_g(cur, mem)
    outer = torch.outer(torch.sigmoid(mem).squeeze(0), torch.cat([q, p]))
    expect_e = GAMMA_ELIGIBILITY * e0 + outer
    b15.mix(q, p, m_t=1.0, update=True)
    assert GAMMA_ELIGIBILITY == 0.8 and ETA_FAST == 0.02
    assert torch.allclose(b15.e_g, expect_e, atol=1e-5)
    expect_w = (ETA_FAST * expect_e).clamp(-CLIP_FAST, CLIP_FAST)
    assert torch.allclose(b15.Wg.weight, expect_w, atol=1e-5)


def test_mix_uses_the_m_from_this_sentence() -> None:
    """混合门这一步用的 m，就是这一句感官拍留下的那个。m 是 0 时 Wg 不动。m 是 0.5 时，改动是满分 m 的一半。"""
    import s5_arch_outer_loop as ol

    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt
    slot = torch.zeros(64)
    slot[0] = 1.0

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, :64] = slot
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        logits = torch.zeros(1, 20)
        logits[0, 0] = 8.0
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": stub.m,
            "m_abs_sum": abs(stub.m),
            "m_signed_sum": stub.m,
            "m_n": 1,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.4, 0.6

    def never_halt(self, h):
        return 0.0

    def same_prop(slot_in):
        return slot.clone()

    def once(m_value: float) -> B15OuterLoop:
        stub.m = m_value
        b14 = B14Proposition()
        b14.propose = same_prop
        b15 = B15OuterLoop()
        b15.Wg.weight.data.zero_()
        b15.e_g.zero_()
        ol.run_one_sample_tick_loop = stub
        ol.prop_gate = always_gate
        ol.B15OuterLoop.halt = never_halt
        run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), b14, b15,
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=True, k_loop=1, update_wg=True,
        )
        return b15

    try:
        quiet = once(0.0)
        half = once(0.5)
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert torch.equal(quiet.Wg.weight, torch.zeros_like(quiet.Wg.weight))
    assert float(quiet.e_g.abs().sum()) > 0.0
    assert torch.allclose(half.e_g, quiet.e_g, atol=1e-5)
    assert torch.allclose(half.Wg.weight, (0.02 * 0.5 * quiet.e_g).clamp(-1, 1), atol=1e-5)


def test_mix_trace_updates_once_per_outer_step() -> None:
    """混合门记分表每个外层步累加一次。这一步里的 8 拍不各累加一次。"""
    import s5_arch_outer_loop as ol
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    rec = rows[0]
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    calls = {"mix": 0, "ticks": []}
    real_mix = ol.B15OuterLoop.mix
    real_tick = ol.run_one_sample_tick_loop

    def wrapped_mix(self, q_k, p_k, m_t=0.0, update=False):
        if update:
            calls["mix"] += 1
        return real_mix(self, q_k, p_k, m_t=m_t, update=update)

    def wrapped_tick(*args, **kwargs):
        calls["ticks"].append(int(kwargs.get("t_steps", args[6] if len(args) > 6 else 8)))
        return real_tick(*args, **kwargs)

    ol.B15OuterLoop.mix = wrapped_mix
    ol.run_one_sample_tick_loop = wrapped_tick
    try:
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=int(rec["label"]), teach=True, k_loop=1, update_wg=True,
        )
    finally:
        ol.B15OuterLoop.mix = real_mix
        ol.run_one_sample_tick_loop = real_tick
    assert out["k_stop"] == 1
    assert calls["mix"] == 1
    assert calls["ticks"] == [8]


def test_sensory_vector_is_normalized_before_the_proposition_gate() -> None:
    """感觉直达先按 8 拍累加，送去比对前再把长度归一成 1。"""
    import s5_arch_outer_loop as ol

    raw = torch.zeros(64)
    raw[0] = 3.0
    raw[1] = 4.0
    seen: list[torch.Tensor] = []
    real_tick = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(*args, **_kwargs):
        blackboard = args[3]
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, 0] = 1.0
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 1,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "last_m_t": 0.0,
            "m_abs_sum": 0.0,
            "m_signed_sum": 0.0,
            "m_n": 0,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": raw.clone(),
            "gate_block_rate": 0.0,
        }

    def wrapped_gate(cand, q, c3, tau=0.15):
        seen.append(c3.detach().clone())
        return True, True, 1.0, 1.0

    def never_halt(self, h):
        return 0.0

    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = wrapped_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=1,
        )
    finally:
        ol.run_one_sample_tick_loop = real_tick
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert len(seen) == 1
    got = seen[0]
    assert abs(float(got.norm()) - 1.0) < 1e-5
    assert torch.allclose(got, raw / raw.norm())
    assert not torch.allclose(got, raw)


def test_fresh_net_matches_the_stated_inits() -> None:
    """Wp 是单位阵。Wg 和 Wh 从 0 开始。快层标准差 0.05。六处 LIF 的 beta 都是 0.9。"""
    torch.manual_seed(0)
    b6 = B6FastLayer()
    b10 = B10Readout()
    b14 = B14Proposition()
    b15 = B15OuterLoop()
    slow = make_b5_lif(beta=0.9)
    for lif in (slow, b6.lif_f, b10.lif, b14.lif_p, b15.lif_g, b15.lif_h):
        assert abs(float(lif.beta) - 0.9) < 1e-6
    assert b14.Wp.bias is None
    assert torch.equal(b14.Wp.weight.detach(), torch.eye(64))
    assert b15.Wg.bias is None
    assert tuple(b15.Wg.weight.shape) == (64, 128)
    assert torch.equal(b15.Wg.weight.detach(), torch.zeros(64, 128))
    assert tuple(b15.Wh.weight.shape) == (1, 8)
    assert torch.equal(b15.Wh.weight.detach(), torch.zeros(1, 8))
    assert torch.equal(b15.Wh.bias.detach(), torch.zeros(1))
    assert tuple(b6.Wf.shape) == (64, 64)
    assert abs(float(b6.Wf.std(unbiased=False)) - 0.05) < 0.005


def test_exam_does_not_move_synapses() -> None:
    """考试只走前向。快层、读出、命题、混合门、停机突触和资格迹都保持原样。"""
    torch.manual_seed(7)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    b15.e_g.add_(0.3)
    b6.e.add_(0.3)
    before = {
        "wf": b6.Wf.clone(),
        "e": b6.e.clone(),
        "b10w": b10.fc.weight.clone(),
        "b10b": b10.fc.bias.clone(),
        "wp": b14.Wp.weight.clone(),
        "wg": b15.Wg.weight.clone(),
        "wh": b15.Wh.weight.clone(),
        "whb": b15.Wh.bias.clone(),
        "eg": b15.e_g.clone(),
    }
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=None, teach=False, k_loop=6,
    )
    assert torch.equal(b6.Wf, before["wf"])
    assert torch.equal(b6.e, before["e"])
    assert torch.equal(b10.fc.weight, before["b10w"])
    assert torch.equal(b10.fc.bias, before["b10b"])
    assert torch.equal(b14.Wp.weight, before["wp"])
    assert torch.equal(b15.Wg.weight, before["wg"])
    assert torch.equal(b15.Wh.weight, before["wh"])
    assert torch.equal(b15.Wh.bias, before["whb"])
    assert torch.equal(b15.e_g, before["eg"])


def test_exam_does_not_step_the_old_halt_adam() -> None:
    """考试把停机优化器留在参数上，也不走旧的自监督那一步。教学仍会走。"""
    import s5_arch_outer_loop as ol

    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 1.0, 1.0

    def never_halt(self, h):
        return 0.0

    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        torch.manual_seed(7)
        b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
        opt = torch.optim.Adam(list(b15.Wh.parameters()), lr=1.0)
        wh0 = b15.Wh.weight.detach().clone()
        whb0 = b15.Wh.bias.detach().clone()
        v = torch.randn(1, 64)
        v = v / v.norm()
        exam = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=3, train_wh_opt=opt,
        )
        assert exam["k_stop"] == 3
        assert all("wh_train_loss" not in step for step in exam["per_step"])
        assert torch.equal(b15.Wh.weight.detach(), wh0)
        assert torch.equal(b15.Wh.bias.detach(), whb0)

        taught = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=0, teach=True, k_loop=3, train_wh_opt=opt,
        )
        assert any("wh_train_loss" in step for step in taught["per_step"])
        assert not torch.equal(b15.Wh.weight.detach(), wh0)
    finally:
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt


def test_exam_does_not_run_the_extra_six_steps() -> None:
    """考试把额外 6 步的开关和优化器留着，也不跑那一遍。教学会跑。"""
    import s5_arch_outer_loop as ol

    calls = {"n": 0}
    real = ol.wh_cap_bce

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    ol.wh_cap_bce = wrapped
    try:
        torch.manual_seed(4)
        b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
        opt = torch.optim.Adam(list(b15.Wh.parameters()), lr=1.0)
        wh0 = b15.Wh.weight.detach().clone()
        v = torch.randn(1, 64)
        v = v / v.norm()
        run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2,
            train_wp_opt=opt, wh_cap_supervise=True,
        )
        assert calls["n"] == 0
        assert torch.equal(b15.Wh.weight.detach(), wh0)

        run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=0, teach=True, k_loop=2,
            train_wp_opt=opt, wh_cap_supervise=True,
        )
        assert calls["n"] == 1
    finally:
        ol.wh_cap_bce = real


def test_exam_answer_is_the_stopped_steps_scores() -> None:
    """考试答案是停下来那一步的 20 类分数。前面那一步的分数不留下。"""
    import s5_arch_outer_loop as ol

    calls = {"n": 0}
    first = torch.zeros(1, 20)
    first[0, 1] = 3.0
    second = torch.zeros(1, 20)
    second[0, 4] = 5.0
    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        calls["n"] += 1
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, 0] = 1.0
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        logits = first if calls["n"] == 1 else second
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.4, 0.6

    def never_halt(self, h):
        return 0.0

    def fixed_prop(_slot):
        return torch.zeros(64)

    b14 = B14Proposition()
    b14.propose = fixed_prop
    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), b14, B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert out["k_stop"] == 2
    assert torch.equal(out["final_logits"], second)
    assert not torch.equal(out["final_logits"], first)


def test_halt_stop_keeps_this_steps_scores() -> None:
    """停机分到了 0.5，停在这一步。答案是这一步的 20 类分数。后面的步不再跑。"""
    import s5_arch_outer_loop as ol

    calls = {"n": 0}
    this_step = torch.zeros(1, 20)
    this_step[0, 2] = 4.0
    later = torch.zeros(1, 20)
    later[0, 8] = 9.0
    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        calls["n"] += 1
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, 0] = 1.0
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        return {
            "acc10_logits": this_step if calls["n"] == 1 else later,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.4, 0.6

    def halt_now(self, h):
        return 0.5

    def fixed_prop(_slot):
        return torch.zeros(64)

    b14 = B14Proposition()
    b14.propose = fixed_prop
    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = halt_now
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), b14, B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=6, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert out["k_stop"] == 1 and out["stop_reason"] == "H1"
    assert calls["n"] == 1
    assert torch.equal(out["final_logits"], this_step)


def test_extra_path_runs_six_steps_even_when_halt_would_stop() -> None:
    """额外那遍按 6 步上限跑。停机分到了也不提前停。没有命题才停。第一步目标是 0。"""
    import s5_arch_outer_loop as ol

    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    v = torch.randn(1, 64)
    v = v / v.norm()

    def no_prop(*_args, **_kwargs):
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "new_or_replaced_slots": set(),
            "c3_cumsum_abs": torch.zeros(64),
            "gate_block_rate": 0.0,
        }

    real_tick = ol.run_one_sample_tick_loop
    ol.run_one_sample_tick_loop = no_prop
    try:
        empty = ol.wh_cap_bce(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9))
    finally:
        ol.run_one_sample_tick_loop = real_tick
    assert empty is None

    calls = {"bce": 0, "halt": 0}
    targets: list[float] = []
    real_bce = b15.halt_bce

    def counting_bce(h_k, target):
        calls["bce"] += 1
        targets.append(float(target))
        return real_bce(h_k, target)

    def counting_halt(_h_k):
        calls["halt"] += 1
        return 1.0

    def always_slot(_v64, _b6, _b10, blackboard, *_args, **_kwargs):
        blackboard.slot_active[0] = True
        blackboard.slot_score[0] = 1.0
        blackboard.slot_vec[0, :64] = torch.ones(64)
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
        }

    def always_pass(*_args, **_kwargs):
        return True, True, 1.0, 1.0

    b15.halt_bce = counting_bce
    b15.halt = counting_halt
    ol.run_one_sample_tick_loop = always_slot
    real_gate = ol.prop_gate
    ol.prop_gate = always_pass
    try:
        loss = ol.wh_cap_bce(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9))
    finally:
        ol.run_one_sample_tick_loop = real_tick
        ol.prop_gate = real_gate
    assert calls["bce"] == 6
    assert calls["halt"] == 0
    assert targets[0] == 0.0
    assert targets[1:] == [1.0, 1.0, 1.0, 1.0, 1.0]
    assert loss is not None


def test_halt_teacher_ignores_the_class_scores() -> None:
    """停机教师看命题之间的余弦。20 类分数的最高类换成另一类，6 个目标不变。感官拍的标签是空的。"""
    import s5_arch_outer_loop as ol

    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    v = torch.randn(1, 64)
    v = v / v.norm()
    labels: list[object] = []

    def slot(_v64, _b6, _b10, blackboard, *_args, y=None, **_kwargs):
        labels.append(y)
        logits = torch.zeros(1, 20)
        logits[0, slot.winner] = 4.0
        blackboard.slot_active[0] = True
        blackboard.slot_score[0] = 1.0
        blackboard.slot_vec[0, :64] = torch.ones(64)
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
        }

    def always_pass(*_args, **_kwargs):
        return True, True, 1.0, 1.0

    runs: list[list[float]] = []
    real_tick = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    ol.run_one_sample_tick_loop = slot
    ol.prop_gate = always_pass
    try:
        for winner in (0, 7):
            slot.winner = winner
            targets: list[float] = []

            def counting_bce(_h_k, target, _targets=targets):
                _targets.append(float(target))
                return torch.zeros(())

            b15.halt_bce = counting_bce
            ol.wh_cap_bce(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9))
            runs.append(targets)
    finally:
        ol.run_one_sample_tick_loop = real_tick
        ol.prop_gate = real_gate
    assert runs[0] == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert runs[1] == runs[0]
    assert labels
    assert all(item is None for item in labels)


def test_exam_sentence_does_not_move_the_character_table() -> None:
    """考试从一句文本走进来。字突触、快层和资格迹保持进入考试时的值。"""
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(1)
    stage1 = ArchStage1(vocab)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    b6.e.add_(0.3)
    syn0 = stage1.syn.weight.detach().clone()
    idf0 = stage1.idf_by_id.detach().clone()
    wf0 = b6.Wf.detach().clone()
    e0 = b6.e.detach().clone()
    v = stage1._b1a_b2a_b3(rows[0]["exam"], torch.device("cpu"))
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=None, teach=False, k_loop=6,
    )
    assert torch.equal(stage1.syn.weight.detach(), syn0)
    assert torch.equal(stage1.idf_by_id.detach(), idf0)
    assert torch.equal(b6.Wf.detach(), wf0)
    assert torch.equal(b6.e.detach(), e0)


def test_character_table_moves_only_when_teaching_stops_at_step_one() -> None:
    """损失只加在停下的那一步。停在第 1 步以后，字表进不了这次反传。上限改成 1 时字表会动。"""
    import chendong_n0_full_arch_persistent as p

    rows, stage1, b6, b10, b14, b15, opt, _opt_wh = p._build(0, "char")
    before = stage1.syn.weight.detach().clone()
    v = stage1._b1a_b2a_b3(rows[0]["teach"], torch.device("cpu"))
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rows[0]["label"]), teach=True, k_loop=6,
        train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
        write_log=[], wh_cap_supervise=True,
    )
    assert out["k_stop"] > 1
    assert torch.equal(stage1.syn.weight.detach(), before)

    rows, stage1, b6, b10, b14, b15, opt, _opt_wh = p._build(0, "char")
    before = stage1.syn.weight.detach().clone()
    v = stage1._b1a_b2a_b3(rows[0]["teach"], torch.device("cpu"))
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rows[0]["label"]), teach=True, k_loop=1,
        train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
        write_log=[], wh_cap_supervise=True,
    )
    assert out["k_stop"] == 1
    assert not torch.equal(stage1.syn.weight.detach(), before)


def test_character_table_adam_counts_only_the_zero_fisher_step() -> None:
    """前 10 条不停在第 1 步时，字表没有梯度，Adam 不计步。
    后 10 条 Fisher 全是 0 时，损失里仍有这一项，梯度是全 0，步数加 1，权重不动。"""
    import chendong_n0_full_arch_persistent as p

    rows, stage1, b6, b10, b14, b15, opt, _opt_wh = p._build(0, "char")
    v = stage1._b1a_b2a_b3(rows[0]["teach"], torch.device("cpu"))
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rows[0]["label"]), teach=True, k_loop=6,
        train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
        write_log=[], wh_cap_supervise=True,
    )
    assert out["k_stop"] > 1
    assert stage1.syn.weight not in opt.state
    assert b10.fc.weight in opt.state

    rows, stage1, b6, b10, b14, b15, opt, _opt_wh = p._build(0, "char")
    named = p._named_ewc(stage1, b10, b14, b15)
    fisher = {key: torch.zeros_like(param) for key, param in named.items()}
    theta = {key: param.detach().clone() for key, param in named.items()}
    before = stage1.syn.weight.detach().clone()
    v = stage1._b1a_b2a_b3(rows[10]["teach"], torch.device("cpu"))
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rows[10]["label"]), teach=True, k_loop=6,
        train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
        write_log=[], wh_cap_supervise=True,
        ewc={
            "fisher": fisher,
            "theta_star": theta,
            "lambda": p.LAMBDA_EWC,
            "named_params": named,
        },
    )
    assert out["k_stop"] > 1
    assert stage1.syn.weight.grad is not None
    assert float(stage1.syn.weight.grad.abs().max()) == 0.0
    assert int(opt.state[stage1.syn.weight]["step"]) == 1
    assert torch.equal(stage1.syn.weight.detach(), before)


def test_teach_and_exam_share_the_same_float_weights() -> None:
    """训练和推理用同一份权重。考试不另做一份量化拷贝。"""
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import UNK, Vocab

    vocab = Vocab(
        char_to_id={UNK: 0, "水": 1},
        df={"水": 1},
        n_sentences=1,
        built_at="t",
    )
    net = ArchStage1(vocab)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    weights = [
        net.syn.weight, b10.fc.weight, b10.fc.bias, b14.Wp.weight,
        b6.Wf, b15.Wg.weight, b15.Wh.weight, b15.Wh.bias,
    ]
    ptrs = [weight.data_ptr() for weight in weights]
    opt = torch.optim.Adam(
        list(net.syn.parameters())
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters()),
        lr=3e-3,
        weight_decay=0.0,
    )
    v = net._b1a_b2a_b3("水", torch.device("cpu"))
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=0, teach=True, k_loop=1, train_wp_opt=opt,
    )
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=None, teach=False, k_loop=1,
    )
    assert [weight.data_ptr() for weight in weights] == ptrs
    assert all(weight.dtype == torch.float32 for weight in weights)


def test_halt_input_matches_the_eight_numbers() -> None:
    """停机输入按正文那 8 个数排。第一步没有上一步，第 1 个记 1。第 8 个是当前步除以 6。"""
    import s5_arch_outer_loop as ol

    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.4, 0.6

    def never_halt(self, h):
        return 0.0

    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        torch.manual_seed(2)
        b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
        v = torch.randn(1, 64)
        v = v / v.norm()
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2,
        )
        scored = [step for step in out["per_step"] if "h_k" in step]
        assert len(scored) == 2
        assert scored[0]["h_k"][0] == 1.0
        assert abs(scored[0]["h_k"][1] - 0.4) < 1e-6
        assert abs(scored[0]["h_k"][2] - 0.6) < 1e-6
        assert abs(scored[0]["h_k"][7] - (1.0 / 6.0)) < 1e-5
        assert abs(scored[1]["h_k"][7] - (2.0 / 6.0)) < 1e-5
        assert scored[1]["h_k"][6] in (0.0, 1.0)
        assert all(len(step["h_k"]) == 8 for step in scored)
    finally:
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt


def test_halt_input_uses_new_slot_count_block_rate_and_margin() -> None:
    """第 4 个是新槽数除以 8，第 5 个是被挡住的比例，第 6 个是分差除以 8。第一步第 7 个是 0，下一步类没变才是 1。"""
    import s5_arch_outer_loop as ol

    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt
    logits = torch.full((1, 20), -100.0)
    logits[0, 0] = 8.0
    logits[0, 1] = 0.0

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, 0] = 1.0
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0, 1, 2, 3},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.25,
            "last_m_t": 0.0,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.2, 0.3

    def never_halt(self, h):
        return 0.0

    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    scored = [step for step in out["per_step"] if "h_k" in step]
    assert len(scored) == 2
    assert abs(scored[0]["h_k"][3] - 0.5) < 1e-6
    assert abs(scored[0]["h_k"][4] - 0.25) < 1e-6
    assert abs(scored[0]["h_k"][5] - 1.0) < 1e-6
    assert scored[0]["h_k"][6] == 0.0
    assert scored[1]["h_k"][6] == 1.0
    assert abs(scored[0]["h_k"][7] - (1.0 / 6.0)) < 1e-5
    assert abs(scored[1]["h_k"][7] - (2.0 / 6.0)) < 1e-5


def test_halt_seventh_stays_zero_when_the_winning_class_changes() -> None:
    """第 7 个数第一步是 0。下一步最高类换了，这个数仍是 0。"""
    import s5_arch_outer_loop as ol

    calls = {"n": 0}
    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        calls["n"] += 1
        logits = torch.zeros(1, 20)
        logits[0, 0 if calls["n"] == 1 else 3] = 8.0
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, 0] = 1.0
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.2, 0.3

    def never_halt(self, h):
        return 0.0

    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    scored = [step for step in out["per_step"] if "h_k" in step]
    assert len(scored) == 2
    assert scored[0]["h_k"][6] == 0.0
    assert scored[1]["h_k"][6] == 0.0


def test_halt_first_number_is_zero_when_the_proposition_does_not_change() -> None:
    """第 1 个数是命题相对上一步的变化。两步命题相同，第二步这个数是 0。第一步仍是 1。"""
    import s5_arch_outer_loop as ol

    same = torch.zeros(64)
    same[0] = 1.0
    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, :64] = same
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        logits = torch.zeros(1, 20)
        logits[0, 0] = 8.0
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.4, 0.6

    def never_halt(self, h):
        return 0.0

    def same_prop(slot):
        return same.clone()

    b14 = B14Proposition()
    b14.propose = same_prop
    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), b14, B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    scored = [step for step in out["per_step"] if "h_k" in step]
    assert len(scored) == 2
    assert scored[0]["h_k"][0] == 1.0
    assert scored[1]["h_k"][0] == 0.0


def test_halt_second_and_third_are_novelty_against_premise_and_sensory() -> None:
    """第 2 个数是命题相对本步前提的新奇。第 3 个数是命题相对感觉直达的新奇。"""
    import s5_arch_outer_loop as ol

    premise = torch.zeros(64)
    premise[0] = 1.0
    premise[1] = 1.0
    premise = premise / premise.norm()
    cand = torch.zeros(64)
    cand[0] = 1.0
    sensory = torch.zeros(64)
    sensory[0] = 1.0
    sensory[2] = 2.0
    sensory_hat = sensory / sensory.norm()
    nov1 = 1.0 - float(torch.nn.functional.cosine_similarity(cand.unsqueeze(0), premise.unsqueeze(0)))
    nov2 = 1.0 - float(torch.nn.functional.cosine_similarity(cand.unsqueeze(0), sensory_hat.unsqueeze(0)))
    assert nov1 > 0.15 and nov2 > 0.15 and abs(nov1 - nov2) > 0.1

    real_loop = ol.run_one_sample_tick_loop
    real_halt = ol.B15OuterLoop.halt

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, 0] = 1.0
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        logits = torch.zeros(1, 20)
        logits[0, 0] = 8.0
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": sensory.clone(),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def never_halt(self, h):
        return 0.0

    def fixed_prop(_slot):
        return cand.clone()

    b14 = B14Proposition()
    b14.propose = fixed_prop
    ol.run_one_sample_tick_loop = stub
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            premise, B6FastLayer(), B10Readout(), b14, B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=1, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.B15OuterLoop.halt = real_halt
    scored = [step for step in out["per_step"] if "h_k" in step]
    assert len(scored) == 1
    assert abs(scored[0]["h_k"][1] - nov1) < 1e-5
    assert abs(scored[0]["h_k"][2] - nov2) < 1e-5


def test_halt_first_number_is_one_minus_cosine_when_the_proposition_changes() -> None:
    """命题换了方向，第 1 个数是 1 减余弦。第一步仍是 1。"""
    import s5_arch_outer_loop as ol

    first = torch.zeros(64)
    first[0] = 1.0
    second = torch.zeros(64)
    second[0] = 1.0
    second[1] = 1.0
    second = second / second.norm()
    change = 1.0 - float(torch.nn.functional.cosine_similarity(second.unsqueeze(0), first.unsqueeze(0)))
    assert 0.2 < change < 0.4

    calls = {"n": 0}
    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, 0] = 1.0
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        logits = torch.zeros(1, 20)
        logits[0, 0] = 8.0
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.4, 0.6

    def never_halt(self, h):
        return 0.0

    def turning(_slot):
        calls["n"] += 1
        return first.clone() if calls["n"] == 1 else second.clone()

    b14 = B14Proposition()
    b14.propose = turning
    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), b14, B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    scored = [step for step in out["per_step"] if "h_k" in step]
    assert len(scored) == 2
    assert scored[0]["h_k"][0] == 1.0
    assert abs(scored[1]["h_k"][0] - change) < 1e-5


def test_halt_sixth_number_is_the_margin_over_eight() -> None:
    """第 6 个数是第 1 名和第 2 名的分差除以 8。6 和 2 的分差给出 0.5。"""
    import s5_arch_outer_loop as ol

    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, 0] = 1.0
        blackboard.slot_score[0] = 1.0
        blackboard.slot_active[0] = True
        logits = torch.zeros(1, 20)
        logits[0, 4] = 6.0
        logits[0, 9] = 2.0
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.4, 0.6

    def never_halt(self, h):
        return 0.0

    def fixed_prop(_slot):
        return torch.zeros(64)

    b14 = B14Proposition()
    b14.propose = fixed_prop
    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), b14, B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=1, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    scored = [step for step in out["per_step"] if "h_k" in step]
    assert len(scored) == 1
    assert abs(scored[0]["h_k"][5] - 0.5) < 1e-5


def test_board_stays_lit_into_the_next_outer_step() -> None:
    """外层下一步开始时，上一步的槽还在。8 拍里每拍乘 0.9，分变成 0.9 的 8 次方。"""
    import s5_arch_outer_loop as ol

    marker = torch.zeros(64)
    marker[4] = 1.0
    bb = Blackboard()
    bb.slot_vec[3, :64] = marker
    bb.slot_score[3] = 1.0
    bb.slot_active[3] = True
    seen: list[tuple[bool, float, torch.Tensor]] = []
    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        seen.append((
            bool(blackboard.slot_active[3]),
            float(blackboard.slot_score[3]),
            blackboard.slot_vec[3, :64].detach().clone(),
        ))
        for _ in range(8):
            blackboard.step({})
        blackboard.slot_vec[9, :64] = 0.0
        blackboard.slot_vec[9, 1] = 1.0
        blackboard.slot_score[9] = 0.5
        blackboard.slot_active[9] = True
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 2,
            "slots_used": 2,
            "new_or_replaced_slots": {9},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 1.0, 1.0

    def never_halt(self, h):
        return 0.0

    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), bb,
            y=None, teach=False, k_loop=2, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert out["k_stop"] == 2
    assert len(seen) == 2
    assert seen[0][0] is True
    assert seen[0][1] == 1.0
    assert torch.equal(seen[0][2], marker)
    assert seen[1][0] is True
    assert abs(seen[1][1] - (0.9 ** 8)) < 1e-5
    assert torch.equal(seen[1][2], marker)


def test_prop_gate_requires_novelty_strictly_above_tau() -> None:
    """命题门要新奇度严格大于 0.15。落在线下的不过，刚过线的过。"""
    q = torch.zeros(64)
    q[0] = 1.0

    def vec(cos: float) -> torch.Tensor:
        v = torch.zeros(64)
        v[0] = cos
        v[1] = (1.0 - cos * cos) ** 0.5
        return v

    pg1, _, nov, _ = prop_gate(vec(0.85), q, q)
    assert nov < 0.15
    assert pg1 is False
    pg1, _, nov, _ = prop_gate(vec(0.8499), q, q)
    assert nov > 0.15
    assert pg1 is True


def test_sensory_gate_fails_at_the_line_while_the_premise_passes() -> None:
    """两条都要新奇度过 0.15。前提过了、感觉直达正好卡在线上，这一条仍不过。"""

    def angled(cos: float) -> torch.Tensor:
        v = torch.zeros(64, dtype=torch.float64)
        v[0] = cos
        v[1] = (1.0 - cos * cos) ** 0.5
        return v

    cand = torch.zeros(64, dtype=torch.float64)
    cand[0] = 1.0
    pg1, pg2, nov1, nov2 = prop_gate(cand, angled(0.84), angled(0.85))
    assert pg1 is True
    assert nov1 > 0.15
    assert nov2 > 0.15
    assert pg2 is False


def test_exact_cosine_still_counts_as_time_to_halt() -> None:
    """余弦正好 0.85 时，1−余弦略大于 0.15。停机教师仍是 1。"""
    a = torch.zeros(64, dtype=torch.float64)
    a[0] = 1.0
    b = torch.zeros(64, dtype=torch.float64)
    b[0] = 0.85
    b[1] = (1.0 - 0.85 * 0.85) ** 0.5
    cos = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)))
    assert cos == 0.85
    feat1 = 1.0 - cos
    assert feat1 > 0.15
    assert halt_target(feat1) == 0.0
    assert halt_target_from_cosine(cos) == 1.0
    """余弦正好是 0.85 时，黑板放行，命题门不过。"""
    q = torch.zeros(64, dtype=torch.float64)
    q[0] = 1.0
    v = torch.zeros(64, dtype=torch.float64)
    v[0] = 0.85
    v[1] = (1.0 - 0.85 * 0.85) ** 0.5
    bb = Blackboard()
    bb.slot_vec = torch.zeros_like(bb.slot_vec, dtype=torch.float64)
    bb.slot_vec[0, :64] = q
    bb.slot_score[0] = 1.0
    bb.slot_active[0] = True
    assert not (bb._novelty(v) < 0.15)
    pg1, pg2, _, _ = prop_gate(v, q, q)
    assert pg1 is False
    assert pg2 is False


def test_outer_loop_keeps_the_same_blackboard() -> None:
    """黑板跨外层步不清空。两步看见的是同一块，开跑前亮着的槽还在。"""
    import s5_arch_outer_loop as ol

    bb = Blackboard()
    bb.slot_active[7] = True
    bb.slot_score[7] = 0.8
    bb.slot_vec[7, 2] = 1.0
    seen: list[int] = []
    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(*args, **kwargs):
        board = args[3]
        seen.append(id(board))
        board.slot_active[0] = True
        board.slot_score[0] = 0.5
        board.slot_vec[0, 0] = 1.0
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 1,
            "replacements": 0,
            "max_active": 2,
            "slots_used": 2,
            "new_or_replaced_slots": {0},
            "last_m_t": 0.0,
            "gate_block_rate": 0.0,
            "c3_cumsum_abs": torch.ones(64),
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 1.0, 1.0

    def never_halt(self, h):
        return 0.0

    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), bb,
            y=None, teach=False, k_loop=2, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert out["k_stop"] == 2
    assert seen == [id(bb), id(bb)]
    assert bool(bb.slot_active[7])
    assert abs(float(bb.slot_score[7]) - 0.8) < 1e-6
    assert float(bb.slot_vec[7, 2]) == 1.0


def test_released_slot_is_not_the_proposition() -> None:
    """本步写过、结束前已经空掉的槽，不能拿来做命题。仍亮的那条才算。"""
    bb = Blackboard()
    vec = torch.ones(64)
    bb.step({"C1": (0.06, vec)})
    for _ in range(7):
        bb.step({})
    assert not bool(bb.slot_active[0])
    assert float(bb.slot_score[0]) == 0.0
    assert select_live_new_slot(bb, {0}) is None

    bb.slot_vec[5, 1] = 1.0
    bb.slot_score[5] = 0.4
    bb.slot_active[5] = True
    assert select_live_new_slot(bb, {0, 5}) == 5


def test_highest_new_slot_is_what_propose_sees() -> None:
    """两个新槽都亮时，分高的那条才送进命题突触。更亮的旧槽不在本步新槽里，不参与。"""
    import s5_arch_outer_loop as ol

    high = torch.zeros(64)
    high[3] = 1.0
    low = torch.zeros(64)
    low[0] = 1.0
    seen: list[torch.Tensor] = []
    real_loop = ol.run_one_sample_tick_loop
    real_propose = ol.B14Proposition.propose

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[2, :64] = low
        blackboard.slot_vec[7, :64] = high
        blackboard.slot_vec[1, :64] = 1.0
        blackboard.slot_score[2] = 0.2
        blackboard.slot_score[7] = 0.9
        blackboard.slot_score[1] = 5.0
        blackboard.slot_active[2] = True
        blackboard.slot_active[7] = True
        blackboard.slot_active[1] = True
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 3,
            "slots_used": 3,
            "new_or_replaced_slots": {2, 7},
            "c3_cumsum_abs": torch.zeros(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def grab(self, slot):
        seen.append(slot.detach().clone())
        return real_propose(self, slot)

    ol.run_one_sample_tick_loop = stub
    ol.B14Proposition.propose = grab
    try:
        b14 = B14Proposition()
        run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), b14, B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=1, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.B14Proposition.propose = real_propose
    assert len(seen) == 1
    assert torch.equal(seen[0], high)
    cand = real_propose(b14, high)
    assert abs(float(cand.norm()) - 1.0) < 1e-4


def test_proposition_sees_only_the_front_64() -> None:
    """命题拿到的是最高新槽的前 64 维。槽后面的数留在黑板上。"""
    import s5_arch_outer_loop as ol

    front = torch.zeros(64)
    front[4] = 1.0
    seen: list[torch.Tensor] = []
    real_loop = ol.run_one_sample_tick_loop
    real_propose = ol.B14Proposition.propose

    def stub(_q, _b6, _b10, blackboard, *_args, **_kwargs):
        blackboard.slot_vec.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_active.zero_()
        blackboard.slot_vec[0, :64] = front
        blackboard.slot_vec[0, 64:] = 9.0
        blackboard.slot_score[0] = 0.8
        blackboard.slot_active[0] = True
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.zeros(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def grab(self, slot):
        seen.append(slot.detach().clone())
        return torch.zeros(64)

    ol.run_one_sample_tick_loop = stub
    ol.B14Proposition.propose = grab
    board = Blackboard()
    try:
        run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), board,
            y=None, teach=False, k_loop=1, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.B14Proposition.propose = real_propose
    assert len(seen) == 1
    assert tuple(seen[0].shape) == (64,)
    assert torch.equal(seen[0], front)
    assert float(board.slot_vec[0, 64]) == 9.0


def test_reinjection_gradient_stops_after_one_premise() -> None:
    """停在第 3 步以后，损失能走到上一步的命题突触，走不到更早的字突触。"""
    import s5_arch_outer_loop as ol

    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 1.0, 1.0

    def never_halt(self, h):
        return 0.0

    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        torch.manual_seed(0)
        stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
        torch.manual_seed(0)
        b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
        rec = rows[0]
        v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=int(rec["label"]), teach=False, k_loop=3,
        )
        assert out["k_stop"] == 3
        torch.nn.functional.cross_entropy(
            out["final_logits"], torch.tensor([int(rec["label"])])
        ).backward()
        assert b14.Wp.weight.grad is not None
        assert float(b14.Wp.weight.grad.abs().sum()) > 0
        assert stage1.syn.weight.grad is None or float(stage1.syn.weight.grad.abs().sum()) == 0.0
    finally:
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt


def test_real_stop_also_cuts_the_character_gradient() -> None:
    """新鲜网上第 0 条真停在第 3 步。损失走到命题突触，不到字突触。"""
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(0)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    rec = rows[0]
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rec["label"]), teach=False, k_loop=6,
    )
    assert out["k_stop"] == 3 and out["stop_reason"] == "H2"
    torch.nn.functional.cross_entropy(
        out["final_logits"], torch.tensor([int(rec["label"])])
    ).backward()
    assert float(b14.Wp.weight.grad.abs().sum()) > 0
    assert stage1.syn.weight.grad is None or float(stage1.syn.weight.grad.abs().sum()) == 0.0


def test_gate_pass_still_mixes_when_the_step_then_stops() -> None:
    """命题门过了就要混合。走到上限停时，新前提不往下送，混合门仍改。没有命题的那一步不混。"""
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    rec = rows[0]
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rec["label"]), teach=True, k_loop=1, update_wg=True,
    )
    assert out["k_stop"] == 1 and out["stop_reason"] == "H3"
    wg_one = b15.Wg.weight.detach().clone()
    eg_one = b15.e_g.detach().clone()
    assert float(wg_one.abs().sum()) > 0
    assert float(eg_one.abs().sum()) > 0

    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    out2 = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rec["label"]), teach=True, k_loop=6, update_wg=True,
    )
    assert out2["k_stop"] == 3 and out2["stop_reason"] == "H2"
    wg_full = b15.Wg.weight.detach().clone()
    eg_full = b15.e_g.detach().clone()
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    out_mix = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rec["label"]), teach=True, k_loop=2, update_wg=True,
    )
    assert out_mix["k_stop"] == 2 and out_mix["stop_reason"] == "H3"
    assert torch.equal(b15.Wg.weight.detach(), wg_full)
    assert torch.equal(b15.e_g.detach(), eg_full)


def test_teach_step_that_stops_later_does_not_move_character_rows() -> None:
    """停在第 2 步时，交叉熵改得到命题突触，改不到字突触。"""
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(0)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    opt = torch.optim.Adam(
        list(stage1.syn.parameters())
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters()),
        lr=3e-3,
        weight_decay=0.0,
    )
    syn0 = stage1.syn.weight.detach().clone()
    wp0 = b14.Wp.weight.detach().clone()
    rec = rows[0]
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rec["label"]), teach=True, k_loop=6,
        train_wp_opt=opt, train_wh_opt=opt, update_wg=True, wh_cap_supervise=True,
    )
    assert out["k_stop"] == 2 and out["stop_reason"] == "H2"
    assert float((b14.Wp.weight.detach() - wp0).abs().sum()) > 0
    assert float((stage1.syn.weight.detach() - syn0).abs().sum()) == 0.0


def test_online_ce_applies_ewc_once_not_per_tick() -> None:
    """O8 每拍交叉熵。EWC 仍是每一句一次，λ 不按 8 拍去乘。"""
    torch.manual_seed(0)
    b6, b10 = B6FastLayer(), B10Readout()
    b14, b15 = B14Proposition(), B15OuterLoop()
    with torch.no_grad():
        b14.Wp.weight.fill_(1.0)
    opt = torch.optim.Adam(list(b14.Wp.parameters()), lr=3e-3, weight_decay=0.0)
    fisher = {"wp": torch.ones_like(b14.Wp.weight)}
    theta = {"wp": torch.zeros_like(b14.Wp.weight)}
    seen: list[torch.Tensor | None] = []
    real_step = opt.step

    def wrapped(*args, **kwargs):
        grad = b14.Wp.weight.grad
        seen.append(None if grad is None else grad.detach().clone())
        return real_step(*args, **kwargs)

    opt.step = wrapped
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=3, teach=True, k_loop=6, train_wp_opt=opt, online_ce=True,
        ewc={
            "fisher": fisher,
            "theta_star": theta,
            "lambda": 100.0,
            "named_params": {"wp": b14.Wp.weight},
        },
    )
    nonzero = [g for g in seen if g is not None]
    assert len(nonzero) == 1
    expected = torch.full_like(b14.Wp.weight, 200.0)
    assert torch.allclose(nonzero[0], expected)


def test_online_ce_runs_halt_bce_once_per_sentence() -> None:
    """O8 每拍交叉熵。停机的二元交叉熵仍是每一句一次，不按拍数乘。"""
    import s5_arch_outer_loop as ol

    calls = {"n": 0}
    real = ol.wh_cap_bce

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    ol.wh_cap_bce = wrapped
    try:
        torch.manual_seed(0)
        b6, b10 = B6FastLayer(), B10Readout()
        b14, b15 = B14Proposition(), B15OuterLoop()
        opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
        v = torch.randn(1, 64)
        v = v / v.norm()
        run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=3, teach=True, k_loop=6, train_wp_opt=opt,
            online_ce=True, wh_cap_supervise=True,
        )
        assert calls["n"] == 1
    finally:
        ol.wh_cap_bce = real


def test_online_ce_keeps_the_fast_local_rule() -> None:
    """O8 不把快层记分表改成这一拍的交叉熵。Adam 里没有 Wf，Wf 仍要按局部规则动。"""
    torch.manual_seed(0)
    b6, b10 = B6FastLayer(), B10Readout()
    b14, b15 = B14Proposition(), B15OuterLoop()
    with torch.no_grad():
        b6.Wf.zero_()
    wf0 = b6.Wf.detach().clone()
    opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
    v = torch.randn(1, 64)
    v = v / v.norm()
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=3, teach=True, k_loop=6, train_wp_opt=opt, online_ce=True,
    )
    assert not torch.equal(b6.Wf.detach(), wf0)
    assert b6.Wf.grad is None


def test_online_ce_skips_the_sentence_end_readout_loss() -> None:
    """O8：8 拍里每一拍做交叉熵。8 拍结束不再另做一次读出交叉熵。"""
    import s5_arch_blackboard as bbmod
    import s5_arch_outer_loop as ol

    outer_calls = {"n": 0}
    tick_calls = {"n": 0}
    real_outer = ol.F.cross_entropy
    real_tick = bbmod.F.cross_entropy

    def wrap_outer(*args, **kwargs):
        outer_calls["n"] += 1
        return real_outer(*args, **kwargs)

    def wrap_tick(*args, **kwargs):
        tick_calls["n"] += 1
        return real_tick(*args, **kwargs)

    ol.F.cross_entropy = wrap_outer
    bbmod.F.cross_entropy = wrap_tick
    try:
        torch.manual_seed(0)
        b6, b10 = B6FastLayer(), B10Readout()
        b14, b15 = B14Proposition(), B15OuterLoop()
        opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
        v = torch.randn(1, 64)
        v = v / v.norm()
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=3, teach=True, k_loop=6, train_wp_opt=opt, online_ce=True,
        )
    finally:
        ol.F.cross_entropy = real_outer
        bbmod.F.cross_entropy = real_tick
    assert outer_calls["n"] == 0
    assert tick_calls["n"] == 8 * int(out["k_stop"])


def test_online_ce_does_not_reach_the_character_table() -> None:
    """O8 每一拍从 B3 的 64 维电流重算。字表不在这一拍的标签梯度里。"""
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    torch.manual_seed(0)
    rec = _facts()[0]
    vocab = build_vocab([rec["teach"]])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10 = B6FastLayer(), B10Readout()
    b14, b15 = B14Proposition(), B15OuterLoop()
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    assert v.requires_grad
    syn0 = stage1.syn.weight.detach().clone()
    read0 = b10.fc.weight.detach().clone()
    opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rec["label"]), teach=True, k_loop=6, train_wp_opt=opt, online_ce=True,
    )
    assert stage1.syn.weight.grad is None
    assert torch.equal(stage1.syn.weight.detach(), syn0)
    assert not torch.equal(b10.fc.weight.detach(), read0)


def test_online_ce_keeps_the_same_outer_halt() -> None:
    """O8 的外层停机与现在这条相同。停机分到 0.5 就停在这一步，后面的步不再跑。"""
    import s5_arch_outer_loop as ol

    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def wrapped_loop(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, online_ce=False, online_opt=None, **kwargs):
        stats = real_loop(
            q, b6, b10, blackboard, lif5, y=y, t_steps=t_steps, teach=teach,
            write_log=write_log, spikes4_override=spikes4_override,
            online_ce=online_ce, online_opt=online_opt,
        )
        if not stats["new_or_replaced_slots"]:
            blackboard.slot_active[0] = True
            blackboard.slot_score[0] = 1.0
            blackboard.slot_vec[0, :64] = 0.1
            stats = dict(stats)
            stats["new_or_replaced_slots"] = {0}
        return stats

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.9, 0.9

    def halt_now(self, h_k):
        return 0.9

    ol.run_one_sample_tick_loop = wrapped_loop
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = halt_now
    try:
        torch.manual_seed(0)
        b6, b10 = B6FastLayer(), B10Readout()
        b14, b15 = B14Proposition(), B15OuterLoop()
        opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
        steps = {"n": 0}
        real_step = opt.step

        def count_step(*args, **kwargs):
            steps["n"] += 1
            return real_step(*args, **kwargs)

        opt.step = count_step
        v = torch.randn(1, 64)
        v = v / v.norm()
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=3, teach=True, k_loop=6, train_wp_opt=opt, online_ce=True,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert out["stop_reason"] == "H1"
    assert out["k_stop"] == 1
    assert steps["n"] == 8


def test_default_outer_cap_stops_at_step_six() -> None:
    """外层上限写明是 6。不另传步数时，走满停在第 6 步。"""
    import s5_arch_outer_loop as ol

    assert ol.K_LOOP == 6
    calls = {"n": 0}
    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def stub(*args, **kwargs):
        calls["n"] += 1
        board = args[3]
        board.slot_active[0] = True
        board.slot_score[0] = 1.0
        board.slot_vec[0, 0] = 1.0
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 1,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "last_m_t": 0.0,
            "m_abs_sum": 0.0,
            "m_signed_sum": 0.0,
            "m_n": 0,
            "gate_block_rate": 0.0,
            "c3_cumsum_abs": torch.ones(64),
        }

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 1.0, 1.0

    def never_halt(self, h):
        return 0.0

    ol.run_one_sample_tick_loop = stub
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, update_wg=False,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert out["k_stop"] == 6
    assert out["stop_reason"] == "H3"
    assert calls["n"] == 6


def test_online_ce_keeps_h2_and_the_step_cap() -> None:
    """O8 的外层与现在这条相同。没有命题就停。走到第 6 步也停。"""
    import s5_arch_outer_loop as ol

    real_loop = ol.run_one_sample_tick_loop
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt

    def wrapped_loop(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, online_ce=False, online_opt=None, **kwargs):
        stats = real_loop(
            q, b6, b10, blackboard, lif5, y=y, t_steps=t_steps, teach=teach,
            write_log=write_log, spikes4_override=spikes4_override,
            online_ce=online_ce, online_opt=online_opt,
        )
        if not stats["new_or_replaced_slots"]:
            blackboard.slot_active[0] = True
            blackboard.slot_score[0] = 1.0
            blackboard.slot_vec[0, :64] = 0.1
            stats = dict(stats)
            stats["new_or_replaced_slots"] = {0}
        return stats

    def never_gate(cand, q, c3, tau=0.15):
        return False, False, 0.0, 0.0

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 0.9, 0.9

    def never_halt(self, h_k):
        return 0.0

    def run_once(gate, halt, k_loop=6):
        torch.manual_seed(0)
        b6, b10 = B6FastLayer(), B10Readout()
        b14, b15 = B14Proposition(), B15OuterLoop()
        opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
        steps = {"n": 0}
        real_step = opt.step

        def count_step(*args, **kwargs):
            steps["n"] += 1
            return real_step(*args, **kwargs)

        opt.step = count_step
        ol.prop_gate = gate
        ol.B15OuterLoop.halt = halt
        v = torch.randn(1, 64)
        v = v / v.norm()
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=3, teach=True, k_loop=k_loop, train_wp_opt=opt, online_ce=True,
        )
        return out, steps["n"]

    ol.run_one_sample_tick_loop = wrapped_loop
    try:
        stopped, n_h2 = run_once(never_gate, never_halt)
        capped, n_h3 = run_once(always_gate, never_halt)
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert stopped["stop_reason"] == "H2"
    assert stopped["k_stop"] == 1
    assert n_h2 == 8
    assert capped["stop_reason"] == "H3"
    assert capped["k_stop"] == 6
    assert n_h3 == 48


def test_o8_teach_consolidates_after_each_sentence() -> None:
    """O8 一句停后的整理与现在这条相同。基线和每拍交叉熵都在句末整理。"""
    import chendong_n0_o8_compare_probe as probe
    from chendong_exam_facts import _facts
    from chendong_n0_full_arch_train import _fresh_same_arch
    from s5_vocab import build_vocab

    saved = (probe.EPOCHS, probe.run_outer_loop, probe.consolidate_sentence)
    calls = {"n": 0, "online": []}
    probe.EPOCHS = 1

    def stub_outer(*_args, **kwargs):
        calls["online"].append(bool(kwargs.get("online_ce")))
        return {"final_logits": torch.zeros(1, 20)}

    def stub_consol(*_args, **_kwargs):
        calls["n"] += 1
        return {"skipped": True}

    probe.run_outer_loop = stub_outer
    probe.consolidate_sentence = stub_consol
    try:
        rows = _facts()[:2]
        vocab = build_vocab([r["teach"] for r in rows])
        stage1, b6, b10, b14, b15, opt, _opt_wh, device = _fresh_same_arch(0, vocab, "char")
        probe._teach(stage1, b6, b10, b14, b15, opt, device, rows, True)
        assert calls["n"] == 2
        assert calls["online"] == [True, True]
        calls["n"] = 0
        calls["online"] = []
        probe._teach(stage1, b6, b10, b14, b15, opt, device, rows, False)
        assert calls["n"] == 2
        assert calls["online"] == [False, False]
    finally:
        probe.EPOCHS, probe.run_outer_loop, probe.consolidate_sentence = saved


def test_o8_script_freezes_old_rows_and_keeps_lambda() -> None:
    """O8 外挂脚本与现在这条相同：阶段二冻住读出第 0–9 行，λ 仍是 100。"""
    import chendong_n0_o8_compare_probe as probe
    from chendong_exam_facts import _facts
    from chendong_n0_full_arch_train import LAMBDA_EWC
    from s5_vocab import build_vocab

    assert LAMBDA_EWC == 100.0
    saved = (probe._teach, probe._hits, probe._fisher)
    seen: list = []
    frozen: list = []
    real_freeze = B10Readout.freeze_fc_rows

    def stub_teach(*args, **_kwargs):
        seen.append(args[9] if len(args) > 9 else None)

    def stub_hits(*_args, **_kwargs):
        return 0

    def stub_fisher(*_args, **_kwargs):
        return {}, {}, {}

    def wrapped_freeze(self, rows):
        frozen.append(list(rows))
        return real_freeze(self, rows)

    probe._teach = stub_teach
    probe._hits = stub_hits
    probe._fisher = stub_fisher
    B10Readout.freeze_fc_rows = wrapped_freeze
    try:
        rows = _facts()
        vocab = build_vocab([r["teach"] for r in rows])
        probe._one(0, rows[:2], rows[2:4], vocab, True)
    finally:
        probe._teach, probe._hits, probe._fisher = saved
        B10Readout.freeze_fc_rows = real_freeze
    assert seen[0] is None
    assert seen[1]["lambda"] == 100.0
    assert frozen == [list(range(0, 10))]


def test_o8_compare_vocab_is_teach_only() -> None:
    """对照词表只有教学句。考句多出来的字，以及表外的字，都不建行。"""
    import chendong_n0_o8_compare_probe as probe

    rows = probe._facts()
    vocab = probe.compare_vocab(rows)
    teach = {ch for rec in rows for ch in rec["teach"]}
    exam_only = {ch for rec in rows for ch in rec["exam"]} - teach
    assert len(rows) == 20
    assert vocab.n_sentences == 20
    for ch in teach:
        assert vocab.id_of(ch) != 0
    for ch in exam_only:
        assert vocab.id_of(ch) == 0
    assert vocab.id_of("龘") == 0


def test_o8_compare_uses_eight_epochs_three_seeds_and_the_twenty_facts() -> None:
    """对照是 8 个 epoch，种子 0、1、2。先教前 10 条，再教后 10 条。"""
    import chendong_n0_o8_compare_probe as probe

    assert probe.EPOCHS == 8
    assert probe.SEEDS == (0, 1, 2)
    rows = probe._facts()
    first, second = probe.split_stages(rows)
    assert [int(r["label"]) for r in first] == list(range(10))
    assert [int(r["label"]) for r in second] == list(range(10, 20))


def test_o8_exam_reads_the_exam_sentence() -> None:
    """三个数用考句，不用教学句。"""
    import chendong_n0_o8_compare_probe as probe

    seen: list[str] = []

    class _Front:
        def _b1a_b2a_b3(self, text, _device):
            seen.append(text)
            return torch.zeros(1, 64)

    saved = probe.run_outer_loop
    probe.run_outer_loop = lambda *_a, **_k: {"final_logits": torch.zeros(1, 20)}
    try:
        rows = [{"exam": "考句甲", "teach": "教句甲", "label": 3}]
        got = probe._hits(_Front(), None, None, None, None, torch.device("cpu"), rows)
    finally:
        probe.run_outer_loop = saved
    assert seen == ["考句甲"]
    assert got == 0


def test_o8_exam_scores_the_stopped_step_and_does_not_teach() -> None:
    """考试关掉更新。三个数是停下来那一步的 20 类分数，对上标签才算对。"""
    import chendong_n0_o8_compare_probe as probe

    calls: list[dict] = []

    class _Front:
        def _b1a_b2a_b3(self, _text, _device):
            return torch.zeros(1, 64)

    def stub(*_args, **kwargs):
        calls.append(kwargs)
        logits = torch.zeros(1, 20)
        logits[0, 4] = 3.0
        return {"final_logits": logits}

    saved = probe.run_outer_loop
    probe.run_outer_loop = stub
    try:
        miss = [{"exam": "甲", "teach": "乙", "label": 1}]
        hit = [{"exam": "甲", "teach": "乙", "label": 4}]
        got_miss = probe._hits(_Front(), None, None, None, None, torch.device("cpu"), miss)
        got_hit = probe._hits(_Front(), None, None, None, None, torch.device("cpu"), hit)
    finally:
        probe.run_outer_loop = saved
    assert got_miss == 0
    assert got_hit == 1
    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["teach"] is False
        assert kwargs["y"] is None
        assert "train_wp_opt" not in kwargs


def test_o8_one_does_not_load_or_save_a_checkpoint() -> None:
    """从初值另起。不载入现检查点，也不写回。"""
    import chendong_n0_o8_compare_probe as probe
    from s5_vocab import build_vocab

    saved = (probe._teach, probe._hits, probe._fisher, torch.load, torch.save)
    probe._teach = lambda *_a, **_k: None
    probe._hits = lambda *_a, **_k: 0
    probe._fisher = lambda *_a, **_k: ({}, {}, {})

    def boom(*_a, **_k):
        raise AssertionError("碰到了检查点读写")

    torch.load = boom
    torch.save = boom
    try:
        rows = probe._facts()
        vocab = build_vocab([r["teach"] for r in rows])
        probe._one(0, rows[:1], rows[1:2], vocab, True)
    finally:
        probe._teach, probe._hits, probe._fisher, torch.load, torch.save = saved


def test_cross_entropy_is_only_the_stopped_step() -> None:
    """交叉熵每条样本只算一次，用的是停下来那一步的 20 类分数。"""
    import s5_arch_outer_loop as ol

    found = False
    real = ol.F.cross_entropy
    for seed in range(8):
        b6, b10, b14, b15, bb = _fresh_pieces(seed)
        torch.manual_seed(seed)
        v = torch.randn(1, 64)
        v = v / v.norm()
        opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3)
        seen: list[torch.Tensor] = []

        def wrapped(logits, target, *args, **kwargs):
            seen.append(logits.detach().clone())
            return real(logits, target, *args, **kwargs)

        ol.F.cross_entropy = wrapped
        try:
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=3, teach=True, k_loop=6, train_wp_opt=opt,
            )
        finally:
            ol.F.cross_entropy = real
        assert len(seen) == 1
        assert torch.allclose(seen[0], out["final_logits"].detach())
        if int(out["k_stop"]) >= 2:
            found = True
            break
    assert found, "8 个种子都在第一步停下，没验到「只取停步、不把前面各步加进损失」"


def test_main_cross_entropy_stays_one_call_when_the_extra_path_runs() -> None:
    """额外那 6 步开着时，主交叉熵仍只算停下来那一步的一次。"""
    import s5_arch_outer_loop as ol

    calls = {"ce": 0, "cap": 0}
    real_ce = ol.F.cross_entropy
    real_cap = ol.wh_cap_bce

    def wrapped_ce(logits, target, *args, **kwargs):
        calls["ce"] += 1
        calls["logits"] = logits.detach().clone()
        return real_ce(logits, target, *args, **kwargs)

    def wrapped_cap(*args, **kwargs):
        calls["cap"] += 1
        return real_cap(*args, **kwargs)

    b6, b10, b14, b15, bb = _fresh_pieces(0)
    opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
    v = torch.zeros(64)
    v[0] = 1.0
    ol.F.cross_entropy = wrapped_ce
    ol.wh_cap_bce = wrapped_cap
    try:
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=3, teach=True, k_loop=1, train_wp_opt=opt, wh_cap_supervise=True,
        )
    finally:
        ol.F.cross_entropy = real_ce
        ol.wh_cap_bce = real_cap
    assert calls["cap"] == 1
    assert calls["ce"] == 1
    assert torch.allclose(calls["logits"], out["final_logits"].detach())


def test_cross_entropy_uses_all_twenty_classes() -> None:
    """交叉熵对全部 20 类算。不是只留下正确类那一维。"""
    import s5_arch_outer_loop as ol

    scores = torch.zeros(1, 20)
    scores[0, 3] = 2.0
    scores[0, 4] = 1.0
    logits = scores.detach().clone().requires_grad_(True)
    seen: dict = {}
    real_ce = ol.F.cross_entropy
    real_tick = ol.run_one_sample_tick_loop

    def wrapped(logits_in, target, *args, **kwargs):
        seen["logits"] = logits_in.detach().clone()
        seen["target"] = target.detach().clone()
        return real_ce(logits_in, target, *args, **kwargs)

    def stub(*_args, **_kwargs):
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 1,
            "replacements": 0,
            "max_active": 0,
            "slots_used": 0,
            "last_m_t": 0.0,
            "m_abs_sum": 0.0,
            "m_signed_sum": 0.0,
            "m_n": 0,
            "new_or_replaced_slots": set(),
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
        }

    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3)
    ol.F.cross_entropy = wrapped
    ol.run_one_sample_tick_loop = stub
    try:
        run_outer_loop(
            torch.zeros(64), b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=3, teach=True, k_loop=1, train_wp_opt=opt,
        )
    finally:
        ol.F.cross_entropy = real_ce
        ol.run_one_sample_tick_loop = real_tick
    assert tuple(seen["logits"].shape) == (1, 20)
    assert int(seen["target"]) == 3
    assert torch.allclose(seen["logits"], scores)


def test_one_sample_takes_one_adam_step() -> None:
    """一句就算外层走了好几步，Adam 也只走一步。"""
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    opt = torch.optim.Adam(
        list(stage1.syn.parameters())
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters()),
        lr=3e-3,
        weight_decay=0.0,
    )
    calls = {"n": 0}
    real_step = opt.step

    def counting_step(*args, **kwargs):
        calls["n"] += 1
        return real_step(*args, **kwargs)

    opt.step = counting_step
    rec = rows[0]
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    out = run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rec["label"]), teach=True, k_loop=6, train_wp_opt=opt,
    )
    assert out["k_stop"] >= 2
    assert calls["n"] == 1


def test_the_net_does_not_freeze_old_readout_rows() -> None:
    """冻住读出第 0 到 9 行是脚本做的。网自己教一步，这几行没有冻结钩子，第 0 行会动。"""
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    row0 = b10.fc.weight[0].detach().clone()
    bias0 = b10.fc.bias[0].detach().clone()
    opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
    rec = rows[0]
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu"))
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
        y=int(rec["label"]), teach=True, k_loop=6, train_wp_opt=opt,
    )
    assert list(getattr(b10, "_frozen_rows", []) or []) == []
    assert not torch.equal(b10.fc.weight[0].detach(), row0)
    assert not torch.equal(b10.fc.bias[0].detach(), bias0)


def test_one_sentence_does_not_save_a_checkpoint() -> None:
    """网自己不决定何时存。教学走完一句，没有写下检查点。"""
    saved: list[object] = []
    real = torch.save

    def catching(*args, **kwargs):
        saved.append(args)

    torch.save = catching
    try:
        v = torch.zeros(64)
        v[0] = 1.0
        b10 = B10Readout()
        opt = torch.optim.Adam(list(b10.parameters()), lr=3e-3, weight_decay=0.0)
        run_outer_loop(
            v, B6FastLayer(), b10, B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=0, teach=True, k_loop=1, train_wp_opt=opt,
        )
    finally:
        torch.save = real
    assert saved == []


def test_second_step_feeds_the_mixed_premise_into_b4() -> None:
    """回注进 B4 的是混合后的新前提，不是原句，也不再查字突触表。"""
    import s5_arch_outer_loop as ol
    import s5_arch_stage1 as stage1_mod
    import s5_b4_latency as b4

    seen_b4: list[torch.Tensor] = []
    mixes: list[tuple[torch.Tensor, torch.Tensor]] = []
    char_calls = {"n": 0}
    real_enc = b4.latency_encode
    real_mix = ol.B15OuterLoop.mix
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt
    real_char = stage1_mod.ArchStage1._b1a_b2a_b3

    def wrapped_enc(v64, t_steps, g=1.0):
        seen_b4.append(v64.detach().clone())
        return real_enc(v64, t_steps, g)

    def wrapped_mix(self, q_k, p_k, m_t=0.0, update=False):
        q_next, g_k = real_mix(self, q_k, p_k, m_t=m_t, update=update)
        mixes.append((q_next.detach().clone(), p_k.detach().clone()))
        return q_next, g_k

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 1.0, 1.0

    def never_halt(self, h):
        return 0.0

    def wrapped_char(self, *args, **kwargs):
        char_calls["n"] += 1
        return real_char(self, *args, **kwargs)

    b4.latency_encode = wrapped_enc
    ol.B15OuterLoop.mix = wrapped_mix
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    stage1_mod.ArchStage1._b1a_b2a_b3 = wrapped_char
    try:
        torch.manual_seed(11)
        b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
        v = torch.randn(1, 64)
        v = v / v.norm()
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2,
        )
        assert out["k_stop"] == 2
        assert len(seen_b4) == 2
        assert len(mixes) == 2
        assert torch.allclose(seen_b4[0].squeeze(0), v.squeeze(0))
        q_next, p_k = mixes[0]
        assert torch.allclose(seen_b4[1].squeeze(0), q_next)
        assert not torch.allclose(q_next, p_k)
        assert not torch.allclose(q_next, v.squeeze(0))
        assert char_calls["n"] == 0
    finally:
        b4.latency_encode = real_enc
        ol.B15OuterLoop.mix = real_mix
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
        stage1_mod.ArchStage1._b1a_b2a_b3 = real_char


def test_reinjected_premise_runs_eight_ticks() -> None:
    """新前提送回 B4，再走 8 拍。第一句也是 8 拍。"""
    import s5_arch_outer_loop as ol
    import s5_b4_latency as b4

    seen: list[int] = []
    real_enc = b4.latency_encode

    def wrapped_enc(v64, t_steps, g=1.0):
        seen.append(int(t_steps))
        spikes = real_enc(v64, t_steps, g)
        assert spikes.shape[0] == 8
        return spikes

    def always_gate(cand, q, c3, tau=0.15):
        return True, True, 1.0, 1.0

    def never_halt(self, h):
        return 0.0

    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt
    b4.latency_encode = wrapped_enc
    ol.prop_gate = always_gate
    ol.B15OuterLoop.halt = never_halt
    try:
        v = torch.randn(1, 64)
        v = v / v.norm()
        out = run_outer_loop(
            v, B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=2,
        )
    finally:
        b4.latency_encode = real_enc
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
    assert out["k_stop"] == 2
    assert seen == [8, 8]


def test_either_failed_proposition_check_stops_without_mixing() -> None:
    """两条里只要有一条不过，这一步就停，并且不混合。"""
    import s5_arch_outer_loop as ol
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    rec = rows[0]
    v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu")).detach()

    def run(pg1: bool, pg2: bool):
        b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
        real = ol.prop_gate

        def stub(cand, q, c3, tau=0.15):
            return pg1, pg2, 1.0, 1.0

        ol.prop_gate = stub
        try:
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
                y=int(rec["label"]), teach=True, k_loop=6, update_wg=True,
            )
        finally:
            ol.prop_gate = real
        return out, b15

    for flags in ((True, False), (False, True)):
        out, b15 = run(*flags)
        assert out["k_stop"] == 1 and out["stop_reason"] == "H2"
        assert out["n_propositions"] == 0
        assert out["per_step"][0]["stop"] == "H2_prop_gate_fail"
        assert out["per_step"][0]["pg1"] is flags[0]
        assert out["per_step"][0]["pg2"] is flags[1]
        assert torch.equal(b15.Wg.weight.detach(), torch.zeros(64, 128))
        assert torch.equal(b15.e_g, torch.zeros(64, 128))


def test_no_live_slot_stops_without_a_proposition() -> None:
    """一步结束时没有仍亮的新槽，这一步就没有命题。停在这一步，不混合。"""
    import s5_arch_outer_loop as ol

    real_loop = ol.run_one_sample_tick_loop
    calls = {"mix": 0, "propose": 0}
    real_mix = ol.B15OuterLoop.mix

    def stub(q, b6, b10, blackboard, lif5, y=None, t_steps=8, teach=False, write_log=None, spikes4_override=None, **kwargs):
        logits = torch.zeros(1, 20)
        logits[0, 0] = 8.0
        return {
            "acc10_logits": logits,
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 0,
            "replacements": 0,
            "max_active": 0,
            "slots_used": 0,
            "new_or_replaced_slots": set(),
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def counting_mix(self, *args, **kwargs):
        calls["mix"] += 1
        return real_mix(self, *args, **kwargs)

    def counting_prop(_slot):
        calls["propose"] += 1
        return torch.zeros(64)

    b14 = B14Proposition()
    b14.propose = counting_prop
    b15 = B15OuterLoop()
    ol.run_one_sample_tick_loop = stub
    ol.B15OuterLoop.mix = counting_mix
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), b14, b15,
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=6, update_wg=True,
        )
    finally:
        ol.run_one_sample_tick_loop = real_loop
        ol.B15OuterLoop.mix = real_mix
    assert out["k_stop"] == 1 and out["stop_reason"] == "H2"
    assert out["n_propositions"] == 0
    assert out["per_step"][0]["stop"] == "H2_no_live_new_slot"
    assert calls["propose"] == 0
    assert calls["mix"] == 0


def test_halt_score_stops_only_after_the_mix() -> None:
    """停机分正好 0.5 时，这一步已经混合，下一圈不再走。差 0.001 不停在这一步。"""
    import s5_arch_outer_loop as ol
    from chendong_exam_facts import _facts
    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab

    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    rec = rows[0]
    real_halt = ol.B15OuterLoop.halt

    def run(score: float):
        torch.manual_seed(0)
        stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
        v = stage1._b1a_b2a_b3(rec["teach"], torch.device("cpu")).detach()
        b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
        mixes = {"n": 0}
        real_mix = ol.B15OuterLoop.mix

        def counting_mix(self, *args, **kwargs):
            mixes["n"] += 1
            return real_mix(self, *args, **kwargs)

        def fixed_halt(self, h_k):
            return score

        ol.B15OuterLoop.halt = fixed_halt
        ol.B15OuterLoop.mix = counting_mix
        try:
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), Blackboard(),
                y=int(rec["label"]), teach=True, k_loop=6, update_wg=True,
            )
        finally:
            ol.B15OuterLoop.halt = real_halt
            ol.B15OuterLoop.mix = real_mix
        return out, b15, mixes["n"]

    out, b15, n_mix = run(0.5)
    assert out["k_stop"] == 1 and out["stop_reason"] == "H1"
    assert out["n_propositions"] == 1 and len(out["per_step"]) == 1
    assert out["per_step"][0]["halt_k"] == 0.5
    assert n_mix == 1
    assert float(b15.Wg.weight.detach().abs().sum()) > 0
    assert float(b15.e_g.abs().sum()) > 0

    out_under, _, n_mix_under = run(0.499)
    assert out_under["stop_reason"] != "H1"
    assert out_under["k_stop"] == 3 and out_under["stop_reason"] == "H2"
    assert out_under["n_propositions"] == 2
    assert n_mix_under == 2


def test_sixth_step_stops_after_the_mix() -> None:
    """停机分不到 0.5、每步都有命题时，走到第 6 步。这一步先混合，再停。"""
    import s5_arch_outer_loop as ol

    mixes = {"n": 0}
    real_mix = ol.B15OuterLoop.mix
    real_gate = ol.prop_gate
    real_halt = ol.B15OuterLoop.halt
    real_tick = ol.run_one_sample_tick_loop

    def counting_mix(self, q_k, p_k, m_t=0.0, update=False):
        mixes["n"] += 1
        return real_mix(self, q_k, p_k, m_t=m_t, update=update)

    def always_slot(_v64, _b6, _b10, blackboard, *_args, **_kwargs):
        blackboard.slot_active.zero_()
        blackboard.slot_score.zero_()
        blackboard.slot_vec.zero_()
        blackboard.slot_active[0] = True
        blackboard.slot_score[0] = 1.0
        blackboard.slot_vec[0, :64] = torch.ones(64)
        return {
            "acc10_logits": torch.zeros(1, 20),
            "acc_ind_logits": torch.zeros(1, 20),
            "acc_f_spikes": torch.zeros(1, 64),
            "acc1_spikes": torch.zeros(1, 64),
            "answer_loss": None,
            "answer_text": None,
            "answer_target_p": None,
            "tick_r64": [],
            "blocked_count": 0,
            "total_candidates": 1,
            "replacements": 0,
            "max_active": 1,
            "slots_used": 1,
            "new_or_replaced_slots": {0},
            "c3_cumsum_abs": torch.ones(64),
            "gate_block_rate": 0.0,
            "last_m_t": 0.0,
        }

    def always_pass(*_args, **_kwargs):
        return True, True, 1.0, 1.0

    def never_halt(self, _h):
        return 0.0

    ol.B15OuterLoop.mix = counting_mix
    ol.prop_gate = always_pass
    ol.B15OuterLoop.halt = never_halt
    ol.run_one_sample_tick_loop = always_slot
    try:
        out = run_outer_loop(
            torch.zeros(64), B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop(),
            lambda: make_b5_lif(beta=0.9), Blackboard(),
            y=None, teach=False, k_loop=6,
        )
    finally:
        ol.B15OuterLoop.mix = real_mix
        ol.prop_gate = real_gate
        ol.B15OuterLoop.halt = real_halt
        ol.run_one_sample_tick_loop = real_tick
    assert out["stop_reason"] == "H3"
    assert out["k_stop"] == 6
    assert mixes["n"] == 6
    assert out["n_propositions"] == 6


def main() -> int:
    test_b14_propose_shape_and_l2norm()
    test_proposition_is_eight_ticks_of_spikes_not_the_linear_output()
    test_zero_spike_count_stays_zero_when_normalized()
    test_proposition_current_is_the_slot_times_wp()
    test_prop_gate_identical_vectors_never_pass()
    test_prop_gate_requires_novelty_strictly_above_tau()
    test_sensory_gate_fails_at_the_line_while_the_premise_passes()
    test_exact_cosine_splits_board_and_proposition()
    test_either_failed_proposition_check_stops_without_mixing()
    test_no_live_slot_stops_without_a_proposition()
    test_halt_score_stops_only_after_the_mix()
    test_sixth_step_stops_after_the_mix()
    test_exact_cosine_still_counts_as_time_to_halt()
    test_b15_mix_initial_bias_near_half()
    test_mix_reads_premise_then_proposition()
    test_mix_uses_each_dimension_rate_then_normalizes()
    test_readout_and_halt_leak_is_point_nine()
    test_membrane_keeps_nine_tenths_then_adds_the_input()
    test_spike_subtracts_the_threshold_on_the_next_tick()
    test_b15_halt_initial_bias_near_quarter()
    test_calibration_constants_stay_out_of_adam()
    test_halt_score_is_the_spike_count_over_eight()
    test_outer_loop_runs_and_stays_within_k_loop()
    test_loop_live_abc_across_samples()
    test_loop_live_d_wp_wg_wh_all_change_after_training()
    test_run_outer_loop_write_log_passthrough()
    test_run_outer_loop_ewc_penalty_pulls_gradient_toward_theta_star()
    test_ewc_penalty_is_one_hundred_times_the_squared_gap()
    test_outer_loop_keeps_the_same_blackboard()
    test_released_slot_is_not_the_proposition()
    test_highest_new_slot_is_what_propose_sees()
    test_proposition_sees_only_the_front_64()
    test_reinjection_gradient_stops_after_one_premise()
    test_real_stop_also_cuts_the_character_gradient()
    test_gate_pass_still_mixes_when_the_step_then_stops()
    test_teach_step_that_stops_later_does_not_move_character_rows()
    test_mix_gate_weight_matches_eligibility_shape()
    test_old_checkpoint_missing_eg_loads_as_zeros()
    test_eg_survives_state_dict()
    test_eg_after_mix_update_roundtrips()
    test_wh_cap_supervise_only_moves_wh()
    test_reinject_keeps_one_step_of_gradient()
    test_wg_update_clips_to_plus_minus_one()
    test_mix_trace_stays_above_one_when_the_weight_clips()
    test_mix_trace_keeps_eight_tenths_then_steps_two_hundredths()
    test_mix_uses_the_m_from_this_sentence()
    test_mix_trace_updates_once_per_outer_step()
    test_sensory_vector_is_normalized_before_the_proposition_gate()
    test_fresh_net_matches_the_stated_inits()
    test_exam_does_not_move_synapses()
    test_exam_does_not_step_the_old_halt_adam()
    test_exam_does_not_run_the_extra_six_steps()
    test_exam_answer_is_the_stopped_steps_scores()
    test_halt_stop_keeps_this_steps_scores()
    test_extra_path_runs_six_steps_even_when_halt_would_stop()
    test_halt_teacher_ignores_the_class_scores()
    test_exam_sentence_does_not_move_the_character_table()
    test_character_table_moves_only_when_teaching_stops_at_step_one()
    test_character_table_adam_counts_only_the_zero_fisher_step()
    test_teach_and_exam_share_the_same_float_weights()
    test_halt_input_matches_the_eight_numbers()
    test_halt_input_uses_new_slot_count_block_rate_and_margin()
    test_halt_seventh_stays_zero_when_the_winning_class_changes()
    test_halt_first_number_is_zero_when_the_proposition_does_not_change()
    test_halt_second_and_third_are_novelty_against_premise_and_sensory()
    test_halt_first_number_is_one_minus_cosine_when_the_proposition_changes()
    test_halt_sixth_number_is_the_margin_over_eight()
    test_board_stays_lit_into_the_next_outer_step()
    test_online_ce_applies_ewc_once_not_per_tick()
    test_online_ce_runs_halt_bce_once_per_sentence()
    test_online_ce_keeps_the_fast_local_rule()
    test_online_ce_skips_the_sentence_end_readout_loss()
    test_online_ce_does_not_reach_the_character_table()
    test_online_ce_keeps_the_same_outer_halt()
    test_default_outer_cap_stops_at_step_six()
    test_online_ce_keeps_h2_and_the_step_cap()
    test_o8_teach_consolidates_after_each_sentence()
    test_o8_script_freezes_old_rows_and_keeps_lambda()
    test_o8_compare_vocab_is_teach_only()
    test_o8_compare_uses_eight_epochs_three_seeds_and_the_twenty_facts()
    test_o8_exam_reads_the_exam_sentence()
    test_o8_exam_scores_the_stopped_step_and_does_not_teach()
    test_o8_one_does_not_load_or_save_a_checkpoint()
    test_cross_entropy_is_only_the_stopped_step()
    test_main_cross_entropy_stays_one_call_when_the_extra_path_runs()
    test_cross_entropy_uses_all_twenty_classes()
    test_one_sample_takes_one_adam_step()
    test_the_net_does_not_freeze_old_readout_rows()
    test_one_sentence_does_not_save_a_checkpoint()
    test_second_step_feeds_the_mixed_premise_into_b4()
    test_reinjected_premise_runs_eight_ticks()
    print("PASS test_s5_arch_outer_loop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
