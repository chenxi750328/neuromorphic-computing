"""第14条：显式有限时间窗脉冲配对 STDP。LTP=pre先发, LTD=post先发；默认不传不改行为。"""
from __future__ import annotations

import torch

from s5_arch_blackboard import B6FastLayer, Blackboard, run_one_sample_tick_loop
from s5_b4_latency import make_b5_lif
from s5_stdp_window import StdpWindow


def _b6():
    torch.manual_seed(0)
    b6 = B6FastLayer()
    with torch.no_grad():
        b6.Wf.zero_()
    return b6


def test_pre_before_post_is_ltp() -> None:
    b6 = _b6()
    w = StdpWindow(b6, window=2, a_plus=0.02, a_minus=0.02)
    s1a = torch.zeros(1, 64); s1a[0, 3] = 1.0
    sf0 = torch.zeros(1, 64)
    sf1 = torch.zeros(1, 64); sf1[0, 7] = 1.0  # post(j=7) 在 pre(i=3) 后 1 拍
    w.record(s1a, sf0)   # t=0: pre i=3 发，post 不发
    w.record(torch.zeros(1, 64), sf1)  # t=1: post j=7 发
    w.apply()
    assert float(b6.Wf[7, 3]) > 0.0, "pre 先 post 后 → Wf[j,i] 增大(LTP)"
    assert float(b6.Wf[3, 7]) == 0.0


def test_post_before_pre_is_ltd() -> None:
    b6 = _b6()
    w = StdpWindow(b6, window=2, a_plus=0.02, a_minus=0.02)
    sf0 = torch.zeros(1, 64); sf0[0, 7] = 1.0  # post j=7 先发
    s1a = torch.zeros(1, 64); s1a[0, 3] = 1.0  # pre i=3 后发
    w.record(torch.zeros(1, 64), sf0)
    w.record(s1a, torch.zeros(1, 64))
    w.apply()
    assert float(b6.Wf[7, 3]) < 0.0, "post 先 pre 后 → Wf[j,i] 减小(LTD)"


def test_outside_window_no_change() -> None:
    b6 = _b6()
    w = StdpWindow(b6, window=1, a_plus=0.02, a_minus=0.02)
    s1a = torch.zeros(1, 64); s1a[0, 3] = 1.0
    sf2 = torch.zeros(1, 64); sf2[0, 7] = 1.0
    w.record(s1a, torch.zeros(1, 64))
    w.record(torch.zeros(1, 64), torch.zeros(1, 64))
    w.record(torch.zeros(1, 64), sf2)  # 相隔 2 拍 > W=1
    w.apply()
    assert float(b6.Wf[7, 3]) == 0.0, "超出时间窗不应改"


def test_clip_and_reset() -> None:
    b6 = _b6()
    w = StdpWindow(b6, window=2, a_plus=5.0, a_minus=5.0)
    s1a = torch.zeros(1, 64); s1a[0, 3] = 1.0
    sf1 = torch.zeros(1, 64); sf1[0, 7] = 1.0
    w.record(s1a, torch.zeros(1, 64))
    w.record(torch.zeros(1, 64), sf1)
    w.apply()
    assert float(b6.Wf[7, 3]) <= 1.0 and float(b6.Wf[7, 3]) >= -1.0, "裁到 ±1"
    w.reset()
    assert w._pre == [] and w._post == []


def test_runner_default_unchanged_and_teach_only() -> None:
    """不传 stdp_win 时 Wf 与原来逐值相同；传了但考试不改 Wf。"""
    from s5_arch_stage1 import ArchStage1
    from s5_arch_blackboard import B10Readout
    from s5_vocab import build_vocab

    vocab = build_vocab(["北京是中国的首都"])
    torch.manual_seed(0)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front="char")
    torch.manual_seed(0)
    b6, b10 = B6FastLayer(), B10Readout()
    v = stage1._b1a_b2a_b3("北京", torch.device("cpu"))

    w0 = b6.Wf.detach().clone()
    with torch.no_grad():
        run_one_sample_tick_loop(v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
                                 y=None, t_steps=8, teach=False)
    assert torch.allclose(b6.Wf, w0), "考试不改 Wf"

    win = StdpWindow(b6, window=2)
    w1 = b6.Wf.detach().clone()
    with torch.no_grad():
        run_one_sample_tick_loop(v, b6, b10, Blackboard(), make_b5_lif(beta=0.9),
                                 y=0, t_steps=8, teach=True, stdp_win=win)
    assert not torch.allclose(b6.Wf, w1), "教句应按窗改 Wf"


def main() -> int:
    test_pre_before_post_is_ltp()
    test_post_before_pre_is_ltd()
    test_outside_window_no_change()
    test_clip_and_reset()
    test_runner_default_unchanged_and_teach_only()
    print("PASS test_s5_stdp_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
