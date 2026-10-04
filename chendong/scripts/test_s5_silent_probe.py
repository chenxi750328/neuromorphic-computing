"""静默突触：字表行先关梯度门，教句出现达 k_wake 次后唤醒。默认空集不改行为。"""
from __future__ import annotations

import torch

from s5_arch_stage1 import ArchStage1
from s5_silent_syn import SilentSynapses, chars_of
from s5_vocab import build_vocab

TEXTS = ["北京是中国的首都", "三角形的内角和是180度"]


def _stage1():
    vocab = build_vocab(TEXTS)
    torch.manual_seed(0)
    return ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front="char")


def test_default_no_silent_and_hook_noop() -> None:
    s1 = _stage1()
    assert s1.n_silent == 0
    s1.syn.weight.grad = None
    v = s1._b1a_b2a_b3("北京", torch.device("cpu"))
    v.sum().backward()
    assert s1.syn.weight.grad is not None  # 无静默时梯度照常


def test_silent_row_grad_zeroed() -> None:
    s1 = _stage1()
    row = s1.vocab.id_of("北")
    s1.set_silent_rows([row])
    assert s1.n_silent == 1
    s1.syn.weight.grad = None
    s1._b1a_b2a_b3("北京", torch.device("cpu")).sum().backward()
    assert float(s1.syn.weight.grad[row].abs().sum()) == 0.0, "静默行梯度应为 0"
    other = s1.vocab.id_of("京")
    assert float(s1.syn.weight.grad[other].abs().sum()) > 0.0, "非静默行不该被清零"


def test_wake_restores_grad() -> None:
    s1 = _stage1()
    row = s1.vocab.id_of("北")
    s1.set_silent_rows([row])
    s1.wake_rows([row])
    assert s1.n_silent == 0
    s1.syn.weight.grad = None
    s1._b1a_b2a_b3("北京", torch.device("cpu")).sum().backward()
    assert float(s1.syn.weight.grad[row].abs().sum()) > 0.0


def test_silent_new_only_marks_unseen_chars() -> None:
    s1 = _stage1()
    seen = chars_of("北京是中国的首都")
    ctrl = SilentSynapses(s1, k_wake=3)
    n = ctrl.silent_new(seen, ["三角形的内角和是180度"])
    # 阶段二里的新字（三、角、形、内、和、度…）应为静默；共享字（是、的…）不静默
    assert n > 0
    assert "三" in ctrl.silent_chars
    assert "是" not in ctrl.silent_chars  # 阶段一已见
    assert ctrl.n_silent == n


def test_observe_wakes_after_k() -> None:
    s1 = _stage1()
    seen = chars_of("北京是中国的首都")
    ctrl = SilentSynapses(s1, k_wake=3)
    ctrl.silent_new(seen, ["三角形的内角和是180度"])
    row = s1.vocab.id_of("三")
    before = ctrl.n_silent
    ctrl.observe("三")
    ctrl.observe("三")
    assert "三" in ctrl.silent_chars, "未到 k_wake 不应唤醒"
    woke = ctrl.observe("三")
    assert "三" in woke, "第 3 次应唤醒"
    assert ctrl.n_silent == before - 1
    s1.syn.weight.grad = None
    s1._b1a_b2a_b3("三", torch.device("cpu")).sum().backward()
    assert float(s1.syn.weight.grad[row].abs().sum()) > 0.0


def main() -> int:
    test_default_no_silent_and_hook_noop()
    test_silent_row_grad_zeroed()
    test_wake_restores_grad()
    test_silent_new_only_marks_unseen_chars()
    test_observe_wakes_after_k()
    print("PASS test_s5_silent_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
