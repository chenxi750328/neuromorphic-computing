"""O2：Wf 两因子 STDP。pre 先发→加强，post 先发→减弱；只看先后，不看对错。不写门禁。"""
from __future__ import annotations

import torch

from s5_arch_blackboard import B6FastLayer, Blackboard, run_one_sample_tick_loop
from s5_b4_latency import make_b5_lif
from s5_o2_stdp import O2Stdp
from s5_arch_stage1 import ArchStage1
from s5_arch_blackboard import B10Readout
from s5_vocab import build_vocab


def _spike(idx: int, n: int) -> torch.Tensor:
    x = torch.zeros(n)
    x[idx] = 1.0
    return x


def test_pre_before_post_strengthens_that_synapse() -> None:
    b6 = B6FastLayer()
    with torch.no_grad():
        b6.Wf.zero_()
    o2 = O2Stdp(b6)
    p, q = 3, 7  # pre dim 3, post dim 7
    o2.step(_spike(p, 64), torch.zeros(64))   # t1: pre fires
    o2.step(torch.zeros(64), _spike(q, 64))   # t2: post fires after
    assert float(b6.Wf[q, p]) > 0, "pre 先发应加强 Wf[post,pre]"


def test_post_before_pre_weakens_that_synapse() -> None:
    b6 = B6FastLayer()
    with torch.no_grad():
        b6.Wf.zero_()
    o2 = O2Stdp(b6)
    p, q = 3, 7
    o2.step(torch.zeros(64), _spike(q, 64))   # t1: post fires first
    o2.step(_spike(p, 64), torch.zeros(64))   # t2: pre fires after
    assert float(b6.Wf[q, p]) < 0, "post 先发应减弱 Wf[post,pre]"


def test_uses_only_spike_order_not_correctness() -> None:
    """同一对脉冲先后，换任何「标签」都得到同一个改权——O2 公式里没有 y/m。"""
    b6a, b6b = B6FastLayer(), B6FastLayer()
    with torch.no_grad():
        b6a.Wf.zero_()
        b6b.Wf.zero_()
    for b6 in (b6a, b6b):
        o2 = O2Stdp(b6)
        o2.step(_spike(1, 64), torch.zeros(64))
        o2.step(torch.zeros(64), _spike(2, 64))
    assert torch.equal(b6a.Wf, b6b.Wf)


def test_weights_clipped_to_pm_one() -> None:
    b6 = B6FastLayer()
    with torch.no_grad():
        b6.Wf.zero_()
    o2 = O2Stdp(b6, a_plus=10.0)
    for _ in range(5):
        o2.step(_spike(0, 64), torch.zeros(64))
        o2.step(torch.zeros(64), _spike(1, 64))
    assert float(b6.Wf.max()) <= 1.0 + 1e-6 and float(b6.Wf.min()) >= -1.0 - 1e-6


def test_o2_path_skips_three_factor_and_updates_wf() -> None:
    """接进 tick 循环：o2_stdp 在时 Wf 动、三重因子迹 e 不动。"""
    vocab = build_vocab(["北京是中国的首都", "水的沸点是100度"])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front="char")
    b6, b10 = B6FastLayer(), B10Readout()
    with torch.no_grad():
        b6.Wf.zero_()
    o2 = O2Stdp(b6)
    w0 = b6.Wf.detach().clone()
    e0 = b6.e.detach().clone()
    v = stage1._b1a_b2a_b3("北京是中国的首都", torch.device("cpu"))
    run_one_sample_tick_loop(
        v, b6, b10, Blackboard(), make_b5_lif(beta=0.9), y=3, t_steps=8, teach=True, o2_stdp=o2
    )
    assert not torch.equal(b6.Wf, w0), "O2 应改 Wf"
    assert torch.equal(b6.e, e0), "O2 在时不应再走三因子（e 不动）"


def test_reset_traces_zeroes_both() -> None:
    b6 = B6FastLayer()
    o2 = O2Stdp(b6)
    o2.step(_spike(0, 64), _spike(1, 64))
    assert float(o2.pre_trace.abs().sum()) > 0
    o2.reset_traces()
    assert float(o2.pre_trace.abs().sum()) == 0 and float(o2.post_trace.abs().sum()) == 0


def main() -> int:
    test_pre_before_post_strengthens_that_synapse()
    test_post_before_pre_weakens_that_synapse()
    test_uses_only_spike_order_not_correctness()
    test_weights_clipped_to_pm_one()
    test_o2_path_skips_three_factor_and_updates_wf()
    test_reset_traces_zeroes_both()
    print("PASS test_s5_o2_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
