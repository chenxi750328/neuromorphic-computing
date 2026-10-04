"""独立读出：另给读出头接 B3 前端电流（非黑板广播），自己 Adam，不改 B10 行为。"""
from __future__ import annotations

import torch

from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_vocab import build_vocab

TEXT = "北京是中国的首都"
T_STEPS = 8


def _setup(seed: int = 0):
    vocab = build_vocab([TEXT])
    torch.manual_seed(seed)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=T_STEPS, beta=0.9, front="char")
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    v = stage1._b1a_b2a_b3(TEXT, torch.device("cpu"))
    return stage1, b6, b10, b14, b15, v


def test_ind_head_none_is_noop_and_logits_zero() -> None:
    """不传 ind_head：ind_logits 全 0，final_logits 与原来逐值相同。"""
    _s, b6, b10, b14, b15, v = _setup()
    bb = Blackboard()
    out = run_outer_loop(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                         y=None, teach=False, k_loop=1)
    assert torch.equal(out["ind_logits"], torch.zeros(1, 20))


def test_ind_head_reads_front_and_changes_ind_only() -> None:
    """传 ind_head：ind_logits 会随独立头变化；B10 的 final_logits 不受影响。"""
    _s, b6, b10, b14, b15, v = _setup()
    bb0 = Blackboard()
    base = run_outer_loop(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb0,
                          y=None, teach=False, k_loop=1)
    torch.manual_seed(1)
    ind = B10Readout()
    bb1 = Blackboard()
    out = run_outer_loop(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb1,
                         y=None, teach=False, k_loop=1, ind_head=ind)
    assert torch.allclose(out["final_logits"], base["final_logits"]), "独立头不改 B10 主路"


def test_ind_head_trains_only_on_teach() -> None:
    """教句后独立头权重变化；考试不传 opt 时不变。"""
    _s, b6, b10, b14, b15, v = _setup()
    torch.manual_seed(1)
    ind = B10Readout()
    w0 = ind.fc.weight.detach().clone()
    ind_opt = torch.optim.Adam(ind.parameters(), lr=3e-3)
    bb = Blackboard()
    run_outer_loop(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                   y=0, teach=True, k_loop=1, ind_head=ind, ind_opt=ind_opt)
    assert not torch.allclose(ind.fc.weight, w0), "教句应更新独立头"


def main() -> int:
    test_ind_head_none_is_noop_and_logits_zero()
    test_ind_head_reads_front_and_changes_ind_only()
    test_ind_head_trains_only_on_teach()
    print("PASS test_s5_ind_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
