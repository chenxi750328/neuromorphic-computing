"""O3：并联全 0 快层。缺省 None 不改行为；零层不改输出；冻旧行只动新行。不写门禁。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import _fresh_same_arch
from chendong_n0_o3_compare_probe import _freeze_linear_old_rows, compare_vocab
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif


def _logits(stage1, b6, b10, b14, b15, device, text, o3=None, o3_input="r64"):
    bb = Blackboard()
    v = stage1._b1a_b2a_b3(text, device)
    with torch.no_grad():
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=None, teach=False, k_loop=6, o3_layer=o3, o3_input=o3_input,
        )
    return out["final_logits"]


def test_o3_none_is_no_op_and_zero_layer_is_identity() -> None:
    rows = _facts()
    vocab = compare_vocab(rows)
    stage1, b6, b10, b14, b15, _opt, _owh, device = _fresh_same_arch(0, vocab, "char")
    a = _logits(stage1, b6, b10, b14, b15, device, rows[0]["teach"])
    zero = nn.Linear(64, 20)
    nn.init.zeros_(zero.weight)
    nn.init.zeros_(zero.bias)
    b = _logits(stage1, b6, b10, b14, b15, device, rows[0]["teach"], zero, "r64")
    assert torch.equal(a, b), "零初始化并联层不应改变读出"


def test_o3_nonzero_layer_changes_output_and_both_inputs_finite() -> None:
    rows = _facts()
    vocab = compare_vocab(rows)
    stage1, b6, b10, b14, b15, _opt, _owh, device = _fresh_same_arch(0, vocab, "char")
    a = _logits(stage1, b6, b10, b14, b15, device, rows[0]["teach"])
    nz = nn.Linear(64, 20)
    nn.init.constant_(nz.weight, 0.1)
    c = _logits(stage1, b6, b10, b14, b15, device, rows[0]["teach"], nz, "r64")
    assert float((a - c).abs().max()) > 1e-6, "非零并联层应改变读出"
    s = _logits(stage1, b6, b10, b14, b15, device, rows[0]["teach"], nz, "s1")
    assert bool(torch.isfinite(s).all()), "s1 输入路径应有限"


def test_freeze_linear_old_rows_keeps_old_rows() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(64, 20)
    nn.init.constant_(layer.weight, 0.2)
    opt = torch.optim.Adam(layer.parameters(), lr=3e-2)
    old_w = layer.weight.data[:10].clone()
    new_w = layer.weight.data[10:].clone()
    restore = _freeze_linear_old_rows(layer, 10)
    x = torch.randn(4, 64)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(layer(x), torch.tensor([15, 16, 17, 18])).backward()
        opt.step()
        restore()
    assert torch.equal(layer.weight.data[:10], old_w), "旧类行被扰动"
    assert not torch.equal(layer.weight.data[10:], new_w), "新类行没动"


def test_o3_layer_receives_gradient_and_updates() -> None:
    rows = _facts()
    vocab = compare_vocab(rows)
    stage1, b6, b10, b14, b15, _opt, _owh, device = _fresh_same_arch(0, vocab, "char")
    for mod in (stage1, b6, b10, b14, b15):
        for p in mod.parameters():
            p.requires_grad_(False)
    o3 = nn.Linear(64, 20)
    nn.init.constant_(o3.weight, 0.05)
    opt3 = torch.optim.Adam(o3.parameters(), lr=3e-2)
    w0 = o3.weight.detach().clone()
    bb = Blackboard()
    v = stage1._b1a_b2a_b3(rows[10]["teach"], device)
    run_outer_loop(
        v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
        y=int(rows[10]["label"]), teach=True, k_loop=6,
        train_wp_opt=opt3, train_wh_opt=None, update_wg=False,
        wh_cap_supervise=False, o3_layer=o3, o3_input="r64",
    )
    assert not torch.equal(o3.weight, w0), "并联层未被更新"


def main() -> int:
    test_o3_none_is_no_op_and_zero_layer_is_identity()
    test_o3_nonzero_layer_changes_output_and_both_inputs_finite()
    test_freeze_linear_old_rows_keeps_old_rows()
    test_o3_layer_receives_gradient_and_updates()
    print("PASS test_s5_o3_probe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
