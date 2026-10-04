#!/usr/bin/env python3
"""包乙防遗忘探针单测。"""
from __future__ import annotations

import torch

from chendong_yi_ewc_probe import _freeze_old_rows, _run
from chendong_exam_facts import _facts
from s5_encode import encode_text
from s5_substrate import SmallReadout


def test_baseline_reproduces_official_yi() -> None:
    """逐样本口径的 baseline 应与官方乙一致：exam_first 0.5、exam_second 0.2、retest 0.0。"""
    r = _run(0, 0.0, 8, "baseline")["ann"]
    assert r["exam_first"] == 0.5, r
    assert r["exam_second"] == 0.2, r
    assert r["retest_first"] == 0.0, r


def test_freeze_old_rows_keeps_old_output_rows() -> None:
    """冻旧类输出行后，训练步不得改动 0–9 行；新行 10–19 应可动。"""
    torch.manual_seed(0)
    net = SmallReadout(n_cls=20)
    opt = torch.optim.Adam(net.parameters(), lr=3e-2)
    rows = _facts()[10:]
    x = encode_text(rows[0]["teach"], 128)
    net.write(x)
    before_w = net.net[2].weight.data[:10].clone()
    before_new = net.net[2].weight.data[10:].clone()
    restore = _freeze_old_rows(net.net[2], k=10)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(net.read(), torch.tensor([int(rows[0]["label"])])).backward()
        opt.step()
        restore()
    assert torch.equal(net.net[2].weight.data[:10], before_w), "旧类输出行被改动"
    assert not torch.equal(net.net[2].weight.data[10:], before_new), "新类输出行没动"


def test_ewc_penalty_pins_weights_to_theta_star() -> None:
    """lambda 极大时 EWC 应把权重钉在 theta_star 附近，位移远小于 baseline。"""
    rows = _facts()
    device = torch.device("cpu")
    from chendong_yi_ewc_probe import _fisher, _train

    torch.manual_seed(0)
    net = SmallReadout(n_cls=20).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    _train(net, opt, rows[:10], "teach", device, 8)
    fisher, theta = _fisher(net, rows[:10], "teach", device)
    w0 = net.net[2].weight.data.clone()

    net2 = SmallReadout(n_cls=20).to(device)
    net2.load_state_dict(net.state_dict())
    opt2 = torch.optim.Adam(net2.parameters(), lr=3e-3)
    _train(net2, opt2, rows[10:], "teach", device, 8, fisher, theta, 1e6)
    drift_ewc = float((net2.net[2].weight.data - w0).abs().mean())

    net3 = SmallReadout(n_cls=20).to(device)
    net3.load_state_dict(net.state_dict())
    opt3 = torch.optim.Adam(net3.parameters(), lr=3e-3)
    _train(net3, opt3, rows[10:], "teach", device, 8)
    drift_base = float((net3.net[2].weight.data - w0).abs().mean())

    assert drift_ewc < drift_base, (drift_ewc, drift_base)


def test_ewc_lifts_retest_over_baseline() -> None:
    """seed0：EWC 应把乙的回考从 0 抬起来。"""
    base = _run(0, 0.0, 8, "baseline")["ann"]["retest_first"]
    ewc = _run(0, 100.0, 8, "ewc")["ann"]["retest_first"]
    assert ewc > base, (ewc, base)


if __name__ == "__main__":
    test_baseline_reproduces_official_yi()
    test_freeze_old_rows_keeps_old_output_rows()
    test_ewc_penalty_pins_weights_to_theta_star()
    test_ewc_lifts_retest_over_baseline()
    print("PASS")
