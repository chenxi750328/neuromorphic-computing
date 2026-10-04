"""O1：三张表记分表。格式对齐 B6（e=σ(膜电位)⊗前脉冲，W+=η·m·e）。不写门禁。"""
from __future__ import annotations

import torch
from torch import nn

from s5_arch_blackboard import B10Readout
from s5_arch_outer_loop import B14Proposition
from s5_arch_stage1 import ArchStage1
from s5_o1_local import O1Local
from s5_vocab import build_vocab

ETA = 0.02


def test_readout_outer_product_index_convention() -> None:
    """e = σ(mem_post) ⊗ r64；fc.weight[post, pre] += η·m·e。"""
    b10 = B10Readout()
    with torch.no_grad():
        b10.fc.weight.zero_()
        b10.fc.bias.zero_()
    o1 = O1Local(readout=b10)
    r64 = torch.randn(64)
    sig = torch.rand(20)
    old = b10.fc.weight.detach().clone()
    o1.touch_readout(r64, sig)
    o1.apply_readout(1.0)
    expect = torch.clamp(old + ETA * (sig.unsqueeze(1) @ r64.unsqueeze(0)), -1.0, 1.0)
    assert torch.allclose(b10.fc.weight, expect, atol=1e-6)


def test_readout_m_zero_is_no_op() -> None:
    b10 = B10Readout()
    o1 = O1Local(readout=b10)
    old = b10.fc.weight.detach().clone()
    o1.touch_readout(torch.randn(64), torch.rand(20))
    o1.apply_readout(0.0)
    assert torch.equal(b10.fc.weight, old)


def test_readout_freeze_rows_keeps_old_rows() -> None:
    b10 = B10Readout()
    with torch.no_grad():
        b10.fc.weight.zero_()
    o1 = O1Local(readout=b10)
    o1.readout_freeze_rows = list(range(0, 10))
    o1.touch_readout(torch.ones(64), torch.ones(20))
    o1.apply_readout(1.0)
    assert torch.equal(b10.fc.weight[:10], torch.zeros(10, 64)), "冻住的旧行被动"
    assert float(b10.fc.weight[10:].abs().sum()) > 0, "新行没动"


def test_syn_only_touches_sentence_chars_and_keeps_row0() -> None:
    vocab = build_vocab(["北京是中国的首都", "水的沸点是100度"])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front="char")
    with torch.no_grad():
        stage1.syn.weight.zero_()
    o1 = O1Local(stage1=stage1)
    text = "北京是中国的首都"
    x_E = torch.zeros(vocab.size)
    for ch in text:
        x_E[vocab.id_of(ch)] += float(stage1.idf_by_id[vocab.id_of(ch)])
    o1.touch_syn(x_E, torch.ones(64))
    o1.apply_syn(1.0)
    # 句中出现过的非零行都变了，句外字行仍是零；第 0 行（<unk>）保持零。
    present = {vocab.id_of(c) for c in text}
    for i in range(vocab.size):
        if i == 0:
            assert torch.equal(stage1.syn.weight[0], torch.zeros(64))
        elif i in present:
            assert float(stage1.syn.weight[i].abs().sum()) > 0
        else:
            assert torch.equal(stage1.syn.weight[i], torch.zeros(64))


def test_prop_outer_product_index_convention() -> None:
    b14 = B14Proposition()
    with torch.no_grad():
        b14.Wp.weight.zero_()
    o1 = O1Local(proposition=b14)
    s = torch.randn(64)
    sig = torch.rand(64)
    o1.touch_prop(s, sig)
    o1.apply_prop(1.0)
    expect = torch.clamp(ETA * (sig.unsqueeze(1) @ s.unsqueeze(0)), -1.0, 1.0)
    assert torch.allclose(b14.Wp.weight, expect, atol=1e-6)


def test_halt_outer_product_and_third_factor() -> None:
    """e_h = σ(mem_h) ⊗ h_k；m_h = 2·目标−1。目标 0 → −1，目标 1 → +1，0.5 → 不动。"""
    from s5_arch_outer_loop import B15OuterLoop

    b15 = B15OuterLoop()
    with torch.no_grad():
        b15.Wh.weight.zero_()
    o1 = O1Local(outer=b15)
    h = torch.randn(8)
    sig = torch.rand(1)
    o1.touch_halt(h, sig)
    o1.apply_halt(1.0)  # m_h = +1
    expect = torch.clamp(ETA * (sig.unsqueeze(1) @ h.unsqueeze(0)), -1.0, 1.0)
    assert torch.allclose(b15.Wh.weight, expect, atol=1e-6)
    # 目标 0 → m_h = −1：从当前向反方向走，权重变小。
    cur = b15.Wh.weight.detach().clone()
    o1.touch_halt(h, sig)
    o1.apply_halt(0.0)
    assert float((b15.Wh.weight - cur).abs().sum()) > 0
    assert float(b15.Wh.weight.abs().sum()) < float(cur.abs().sum()) + 1e-6
    # 目标 0.5 → m_h = 0：不动。
    cur2 = b15.Wh.weight.detach().clone()
    o1.touch_halt(h, sig)
    o1.apply_halt(0.5)
    assert torch.equal(b15.Wh.weight, cur2)


def test_halt_gate_shape() -> None:
    from s5_arch_outer_loop import B15OuterLoop

    b15 = B15OuterLoop()
    sig = b15.halt_gate(torch.randn(8))
    assert sig.shape == (1,) and bool(torch.isfinite(sig).all())


def test_propose_return_gate_shape() -> None:
    b14 = B14Proposition()
    out, sig = b14.propose(torch.randn(64), return_gate=True)
    assert out.shape == (64,) and sig.shape == (64,)
    assert bool(torch.isfinite(sig).all())


def main() -> int:
    test_readout_outer_product_index_convention()
    test_readout_m_zero_is_no_op()
    test_readout_freeze_rows_keeps_old_rows()
    test_syn_only_touches_sentence_chars_and_keeps_row0()
    test_prop_outer_product_index_convention()
    test_halt_outer_product_and_third_factor()
    test_halt_gate_shape()
    test_propose_return_gate_shape()
    print("PASS test_s5_o1_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
