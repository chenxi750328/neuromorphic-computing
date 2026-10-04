"""安全旁路：答题时刻置信度门控的最近原型规则。不改权重、不改 8 拍。"""
from __future__ import annotations

import torch

from s5_safety_bypass import SafetyBypass


def test_confident_uses_argmax() -> None:
    bp = SafetyBypass(conf_threshold=0.5)
    bp.observe(3, torch.tensor([1.0, 0.0, 0.0]))
    logits = torch.tensor([10.0, 0.0, 0.0, 0.0])  # softmax 近 1，置信度高
    pred, did = bp.decide(logits, torch.tensor([0.0, 1.0, 0.0]))
    assert pred == 0 and did is False


def test_low_conf_falls_back_to_nearest_prototype() -> None:
    bp = SafetyBypass(conf_threshold=0.9)
    bp.observe(2, torch.tensor([0.0, 0.0, 1.0]))
    # 均匀 logits → 置信度低 → 走规则，最近原型是类 2
    logits = torch.zeros(4)
    pred, did = bp.decide(logits, torch.tensor([0.0, 0.0, 1.0]))
    assert pred == 2 and did is True
    assert bp.n_bypass == 1 and bp.n_total == 1


def test_no_prototype_never_bypasses() -> None:
    bp = SafetyBypass(conf_threshold=0.99)
    logits = torch.zeros(3)
    pred, did = bp.decide(logits, torch.tensor([1.0, 0.0, 0.0]))
    assert did is False  # 没有原型就不旁路


def test_observe_is_running_mean() -> None:
    bp = SafetyBypass()
    bp.observe(0, torch.tensor([1.0, 0.0]))
    bp.observe(0, torch.tensor([0.0, 1.0]))
    assert torch.allclose(bp.protos[0], torch.tensor([0.5, 0.5]))
    assert bp.counts[0] == 2


def main() -> int:
    test_confident_uses_argmax()
    test_low_conf_falls_back_to_nearest_prototype()
    test_no_prototype_never_bypasses()
    test_observe_is_running_mean()
    print("PASS test_s5_safety_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
