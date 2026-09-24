"""B14+B15 外层循环测试：形状/门控/停机机制基础正确性 + LOOP-LIVE 全四条判据。

(a)(b)(c) 用纯前向随机样本核；(d)（Wp/Wg/Wh 相对初值真的变了）接了三条训练回路：
Wp 走慢核反传（同 B2a/B10 一个 Adam 组）、Wh 走自监督反传（教师=命题收敛度）、
Wg 走快层同拍局部规则（同构外推自 B6 的 Wf，见 s5_arch_outer_loop.py 说明）。
黑板每句独立重开，Wp/Wg/Wh/B10 跨句子持久（同 FAST-LIVE 的架构点）。
"""
from __future__ import annotations

import sys

import torch

from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, prop_gate, run_outer_loop
from s5_b4_latency import make_b5_lif


def test_b14_propose_shape_and_l2norm() -> None:
    torch.manual_seed(0)
    b14 = B14Proposition()
    slot = torch.randn(64)
    cand = b14.propose(slot)
    assert cand.shape == (64,)
    assert abs(float(cand.norm()) - 1.0) < 1e-4 or float(cand.norm()) == 0.0


def test_prop_gate_identical_vectors_never_pass() -> None:
    v = torch.randn(64)
    v = v / v.norm()
    pg1, pg2, nov1, nov2 = prop_gate(v, v, v)
    assert pg1 is False and pg2 is False
    assert nov1 == 0.0 and nov2 == 0.0


def test_b15_mix_initial_bias_near_half() -> None:
    """初值标定：恒定输入下 g ≈ 0.5（8拍发4个/8=0.5），对应「等权混合」起点。"""
    torch.manual_seed(1)
    b15 = B15OuterLoop()
    q = torch.zeros(64)
    p = torch.ones(64)
    q_next, g_k = b15.mix(q, p)
    assert g_k.shape == (64,)
    assert abs(float(g_k.mean()) - 0.5) < 0.15  # 标定允许一点数值误差


def test_b15_halt_initial_bias_near_quarter() -> None:
    torch.manual_seed(2)
    b15 = B15OuterLoop()
    h = torch.zeros(8)
    halt_k = b15.halt(h)
    assert abs(halt_k - 0.25) < 0.15
    assert halt_k < 0.5, "初始应倾向继续想（halt_k < 0.5）"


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
    """LOOP-LIVE (d)：教学阶段结束时 Wp/Wg/Wh 相对初值必须真的变了。
    Wp 走慢核反传那条路（同 B2a/B10 一个 Adam 组）；Wh 走自监督反传（教师=命题
    收敛与否，不用标签）；Wg 走快层同拍局部规则（与 B6 的 Wf 同一个 m，同构外推，
    详见 s5_arch_outer_loop.py::B15OuterLoop.mix 的说明，不是凭空发明）。
    """
    import torch.optim as optim

    from s5_arch_stage1 import ArchStage1
    from s5_vocab import build_vocab
    from chendong_exam_facts import _facts

    torch.manual_seed(9)
    rows = _facts()[:6]  # 小批量，够触发训练即可，不追求整卷收敛
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(9)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()

    wp_init = b14.Wp.weight.clone()
    wg_init = b15.Wg.weight.clone()
    wh_init = b15.Wh.weight.clone()

    opt_wp = optim.Adam(
        list(stage1.syn.parameters()) + list(b10.parameters()) + list(b14.Wp.parameters()), lr=3e-3
    )
    opt_wh = optim.Adam(b15.Wh.parameters(), lr=1e-2)

    device = torch.device("cpu")
    for rec in rows:
        bb = Blackboard()  # 黑板每句独立重开，不跨句子共享（同 FAST-LIVE 的架构点）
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
            train_wp_opt=opt_wp,
            train_wh_opt=opt_wh,
            update_wg=True,
        )

    wp_changed = float((b14.Wp.weight - wp_init).norm())
    wg_changed = float((b15.Wg.weight - wg_init).norm())
    wh_changed = float((b15.Wh.weight - wh_init).norm())
    print("wp_changed", wp_changed, "wg_changed", wg_changed, "wh_changed", wh_changed)

    assert wp_changed > 0.0, "LOOP-LIVE(d) 未过：Wp 未变"
    assert wg_changed > 0.0, "LOOP-LIVE(d) 未过：Wg 未变"
    assert wh_changed > 0.0, "LOOP-LIVE(d) 未过：Wh 未变"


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


def main() -> int:
    test_b14_propose_shape_and_l2norm()
    test_prop_gate_identical_vectors_never_pass()
    test_b15_mix_initial_bias_near_half()
    test_b15_halt_initial_bias_near_quarter()
    test_outer_loop_runs_and_stays_within_k_loop()
    test_loop_live_abc_across_samples()
    test_loop_live_d_wp_wg_wh_all_change_after_training()
    test_run_outer_loop_write_log_passthrough()
    test_run_outer_loop_ewc_penalty_pulls_gradient_toward_theta_star()
    print("PASS test_s5_arch_outer_loop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
