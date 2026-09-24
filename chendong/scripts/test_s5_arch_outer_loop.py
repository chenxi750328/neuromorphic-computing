"""B14+B15 外层循环测试：形状/门控/停机机制基础正确性 + LOOP-LIVE (a)(b)(c) 雏形。

LOOP-LIVE (d)（Wp/Wg/Wh 相对初值真的变了）需要训练循环，本文件未接训练，
不在这里断言，如实留白（见 s5_arch_outer_loop.py 头部说明）。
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


def main() -> int:
    test_b14_propose_shape_and_l2norm()
    test_prop_gate_identical_vectors_never_pass()
    test_b15_mix_initial_bias_near_half()
    test_b15_halt_initial_bias_near_quarter()
    test_outer_loop_runs_and_stays_within_k_loop()
    test_loop_live_abc_across_samples()
    print("PASS test_s5_arch_outer_loop")
    return 0


if __name__ == "__main__":
    sys.exit(main())
