"""O6：长新连接（B6 生长矩阵 G）。默认零不改行为；门=B8 τ；cap 封顶。"""
from __future__ import annotations

import torch

from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_o6_growth import O6Growth
from s5_vocab import build_vocab

TEXT = "北京是中国的首都"
T_STEPS = 8


def _b6():
    torch.manual_seed(0)
    return B6FastLayer()


def test_g_starts_zero_and_default_identical() -> None:
    """G 初值全 0；step 前向含 G 但零初值不改变结果。"""
    b6 = _b6()
    assert float(b6.G.abs().sum()) == 0.0
    s1 = torch.zeros(1, 64)
    s1[0, 3] = 1.0
    fb = torch.zeros(64)
    sf1, _ = b6.step(s1, fb, b6.lif_f.init_leaky())
    # 手动拿掉 G 也应逐值相同
    b6b = _b6()
    wf_in = s1 @ b6b.Wf.detach().clone().T + fb.unsqueeze(0)
    sf2, _ = b6b.lif_f(wf_in, b6b.lif_f.init_leaky())
    assert torch.allclose(sf1, sf2)


def test_tau_is_b8_threshold_and_default_gate() -> None:
    b6 = _b6()
    o6 = O6Growth(b6)
    assert o6.tau == 0.15
    assert o6.novelty(torch.zeros(64)) == 1.0  # 无原型判新


def test_first_sentence_grows_top_m_pairs() -> None:
    b6 = _b6()
    o6 = O6Growth(b6, top_m=4, g0=0.1, cap=256)
    v = torch.zeros(64)
    for i in range(4):
        v[i] = 1.0
    added = o6.maybe_grow(v)
    assert added == 4 * 3, added  # top-4 两两有序非对角 = 12
    assert o6.n_nonzero() == 12
    assert len(o6.protos) == 1


def test_similar_sentence_blocked_no_growth() -> None:
    b6 = _b6()
    o6 = O6Growth(b6, top_m=4, g0=0.1, cap=256)
    v = torch.zeros(64)
    for i in range(4):
        v[i] = 1.0
    o6.maybe_grow(v)
    before = o6.n_nonzero()
    added = o6.maybe_grow(v.clone())  # 逐值相同 → nov=0 ≤ τ，挡掉
    assert added == 0
    assert o6.n_nonzero() == before


def test_cap_limits_nonzero() -> None:
    """cap 封顶：连教很多互不相同的句子，非零连接数不超过 cap。"""
    b6 = _b6()
    cap = 20
    o6 = O6Growth(b6, top_m=4, g0=0.1, cap=cap)
    for i in range(30):
        v = torch.zeros(64)
        base = (i * 4) % 60
        for j in range(4):
            v[(base + j) % 64] = 1.0
        o6.maybe_grow(v)
    assert o6.n_nonzero() <= cap, o6.n_nonzero()


def test_runner_wires_growth_only_on_teach() -> None:
    """run_outer_loop 传 o6_growth 时仅教句长连接；不传不长。"""
    vocab = build_vocab([TEXT])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=T_STEPS, beta=0.9, front="char")
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    v = stage1._b1a_b2a_b3(TEXT, torch.device("cpu"))
    o6 = O6Growth(b6)
    bb = Blackboard()
    with torch.no_grad():
        run_outer_loop(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                       y=0, teach=False, k_loop=2, o6_growth=o6)
    assert o6.n_nonzero() == 0, "考试不长连接"
    _s, b6x, b10x, b14x, b15x, vx = stage1, b6, b10, b14, b15, v
    bb2 = Blackboard()
    with torch.no_grad():
        run_outer_loop(vx, b6x, b10x, b14x, b15x, lambda: make_b5_lif(beta=0.9), bb2,
                       y=0, teach=True, k_loop=2, o6_growth=o6)
    assert o6.n_nonzero() > 0, "教句应长连接"


def main() -> int:
    test_g_starts_zero_and_default_identical()
    test_tau_is_b8_threshold_and_default_gate()
    test_first_sentence_grows_top_m_pairs()
    test_similar_sentence_blocked_no_growth()
    test_cap_limits_nonzero()
    test_runner_wires_growth_only_on_teach()
    print("PASS test_s5_o6_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
