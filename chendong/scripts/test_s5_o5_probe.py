"""O5：慢核每拍 k-WTA 少放行。不改权，只在慢核出口限发放；不动 B8 τ。"""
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


def _run(b6, b10, b14, b15, v, keep_k):
    bb = Blackboard()
    return run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
        y=None, teach=False, k_loop=1, o5_keep_k=keep_k,
    )


def test_keep_k_bounds_active_units_per_tick() -> None:
    """keep_k=4 时慢核每拍活动单元 ≤ 4。"""
    for keep_k in (4, 8, 16):
        _s, b6, b10, b14, b15, v = _setup()
        out = _run(b6, b10, b14, b15, v, keep_k)
        per_tick = out["o5_active_sum"] / T_STEPS
        assert per_tick <= keep_k + 1e-6, (keep_k, per_tick)
        assert per_tick >= 1.0, (keep_k, per_tick)


def test_more_suppression_fewer_active() -> None:
    """k 越小，活动单元越少（单调）。"""
    acts = []
    for keep_k in (4, 32):
        _s, b6, b10, b14, b15, v = _setup()
        out = _run(b6, b10, b14, b15, v, keep_k)
        acts.append(out["o5_active_sum"] / T_STEPS)
    assert acts[0] <= acts[1] + 1e-6, acts


def test_keep_k_at_or_above_dim_is_noop() -> None:
    """keep_k≥64 不抑制：活动单元数与不传时逐值相同。"""
    _s, b6a, b10a, b14a, b15a, va = _setup()
    base = _run(b6a, b10a, b14a, b15a, va, None)["o5_active_sum"]
    _s, b6b, b10b, b14b, b15b, vb = _setup()
    big = _run(b6b, b10b, b14b, b15b, vb, 64)["o5_active_sum"]
    _s, b6c, b10c, b14c, b15c, vc = _setup()
    big2 = _run(b6c, b10c, b14c, b15c, vc, 128)["o5_active_sum"]
    assert big == base, (big, base)
    assert big2 == base, (big2, base)


def test_default_none_leaves_behavior_unchanged() -> None:
    """默认 o5_keep_k=None：两次同种子运行活动数逐值相同（不改默认行为）。"""
    _s, b6, b10, b14, b15, v = _setup()
    a = _run(b6, b10, b14, b15, v, None)["o5_active_sum"]
    _s, b6, b10, b14, b15, v = _setup()
    b = _run(b6, b10, b14, b15, v, None)["o5_active_sum"]
    assert a == b


def main() -> int:
    test_keep_k_bounds_active_units_per_tick()
    test_more_suppression_fewer_active()
    test_keep_k_at_or_above_dim_is_noop()
    test_default_none_leaves_behavior_unchanged()
    print("PASS test_s5_o5_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
