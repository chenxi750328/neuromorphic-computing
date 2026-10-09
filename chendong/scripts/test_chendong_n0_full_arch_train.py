"""完备架构主训脚本（`chendong_n0_full_arch_train.py`）的字面守卫。

守什么：
- **冻行的 Adam 动量必须清零**。只清梯度是不够的：阶段一留下的 Adam 动量
  会让 `opt.step()` 继续改这些冻行。`zero_frozen_b10_moments` 就是这一刀，
  被 15+ 个 N0 探针共用，此前**零单测**；若有人把它改错（漏 `exp_avg_sq`、
  切错行、`return` 改 `continue` 等），冻行会被静默改动而无人报警。
- 冻行 + 清动量之后，**一次优化步不得改动冻行权重/偏置**（同一个契约的端到端面）。
- 冻行的梯度 hook 真把冻行梯度清零、新行梯度保留。
- `OLD_ROWS` / `EPOCHS` / `LAMBDA_EWC` 是设计稿 §三 钉死的量。
- 写字路径拆成两个进程后，阶段二只载入存盘，不回放前 10。默认仍是一个进程跑完。

不改任何机制/判据；只加断言。
"""
from __future__ import annotations

import torch
import torch.optim as optim
from torch.nn import functional as F

from chendong_n0_full_arch_train import (
    EPOCHS,
    LAMBDA_EWC,
    OLD_ROWS,
    zero_frozen_b10_moments,
)
from s5_arch_blackboard import B10Readout

N_CLS = 20
N_FROZEN = 10


def _b10_with_momentum(steps: int = 3) -> tuple[B10Readout, optim.Adam]:
    """跑几步让 Adam 攒下 exp_avg / exp_avg_sq，且新旧两段都非零。"""
    torch.manual_seed(0)
    b10 = B10Readout(n_cls=N_CLS)
    opt = optim.Adam(b10.parameters(), lr=3e-2)
    for _ in range(steps):
        opt.zero_grad()
        x = torch.randn(64)
        y = int(torch.randint(0, N_CLS, (1,)).item())
        F.cross_entropy(b10.fc(x).unsqueeze(0), torch.tensor([y])).backward()
        opt.step()
    return b10, opt


def test_zero_frozen_b10_moments_zeroes_only_frozen_rows() -> None:
    """冻行的 exp_avg / exp_avg_sq 归零，新行原样不动。"""
    b10, opt = _b10_with_momentum()
    st = opt.state[b10.fc.weight]
    before_avg = st["exp_avg"].detach().clone()
    before_sq = st["exp_avg_sq"].detach().clone()
    # 前置：动量确实攒满了，否则本条测不出「只清冻行」
    assert before_avg[:N_FROZEN].abs().sum() > 0.0
    assert before_avg[N_FROZEN:].abs().sum() > 0.0

    zero_frozen_b10_moments(opt, b10)

    st = opt.state[b10.fc.weight]
    assert torch.equal(st["exp_avg"][:N_FROZEN], torch.zeros(N_FROZEN, 64))
    assert torch.equal(st["exp_avg_sq"][:N_FROZEN], torch.zeros(N_FROZEN, 64))
    assert torch.equal(st["exp_avg"][N_FROZEN:], before_avg[N_FROZEN:])
    assert torch.equal(st["exp_avg_sq"][N_FROZEN:], before_sq[N_FROZEN:])


def test_zero_frozen_b10_moments_also_covers_the_bias() -> None:
    """偏置行同样要清（漏了偏置=冻行偏置仍被动量改）。"""
    b10, opt = _b10_with_momentum()
    assert opt.state[b10.fc.bias]["exp_avg"][:N_FROZEN].abs().sum() > 0.0

    zero_frozen_b10_moments(opt, b10)

    assert torch.equal(
        opt.state[b10.fc.bias]["exp_avg"][:N_FROZEN], torch.zeros(N_FROZEN)
    )
    assert torch.equal(
        opt.state[b10.fc.bias]["exp_avg_sq"][:N_FROZEN], torch.zeros(N_FROZEN)
    )


def test_zero_frozen_b10_moments_is_safe_without_state() -> None:
    """还没 step 过（无 state）时不得抛异常。"""
    torch.manual_seed(0)
    b10 = B10Readout(n_cls=N_CLS)
    opt = optim.Adam(b10.parameters(), lr=3e-3)
    zero_frozen_b10_moments(opt, b10)  # 无 state，安全返回


def test_zero_frozen_b10_moments_tolerates_partial_state() -> None:
    """state 存在但缺 exp_avg/exp_avg_sq（部分初始化）时不得抛异常。"""
    torch.manual_seed(0)
    b10 = B10Readout(n_cls=N_CLS)
    opt = optim.Adam(b10.parameters(), lr=3e-3)
    opt.state[b10.fc.weight] = {"step": torch.tensor(1.0)}
    zero_frozen_b10_moments(opt, b10)  # 缺键，安全跳过


def test_freeze_hook_zeroes_frozen_row_gradients() -> None:
    """冻行的梯度 hook：冻行梯度清零，新行梯度保留。"""
    torch.manual_seed(0)
    b10 = B10Readout(n_cls=N_CLS)
    b10.freeze_fc_rows(OLD_ROWS)
    assert b10._frozen_rows == list(range(N_FROZEN))

    x = torch.randn(64)
    b10.fc(x).sum().backward()

    assert b10.fc.weight.grad[:N_FROZEN].abs().sum() == 0.0
    assert b10.fc.weight.grad[N_FROZEN:].abs().sum() > 0.0
    assert b10.fc.bias.grad[:N_FROZEN].abs().sum() == 0.0


def test_frozen_rows_pinned_through_a_step() -> None:
    """冻行 + 清动量后，一次带动的优化步不得改动冻行（端到端面）。"""
    b10, opt = _b10_with_momentum()
    b10.freeze_fc_rows(OLD_ROWS)
    zero_frozen_b10_moments(opt, b10)

    w_before = b10.fc.weight.detach().clone()
    b_before = b10.fc.bias.detach().clone()

    opt.zero_grad()
    x = torch.randn(64)
    y = int(torch.randint(0, N_CLS, (1,)).item())
    F.cross_entropy(b10.fc(x).unsqueeze(0), torch.tensor([y])).backward()
    opt.step()

    assert torch.equal(b10.fc.weight.detach()[:N_FROZEN], w_before[:N_FROZEN]), (
        "冻行权重被改——zero_frozen_b10_moments 或 hook 失效"
    )
    assert torch.equal(b10.fc.bias.detach()[:N_FROZEN], b_before[:N_FROZEN]), (
        "冻行偏置被改"
    )
    # 选择性：新行仍在学（钉子是局部的，不是把整层冻死）
    assert not torch.equal(b10.fc.weight.detach()[N_FROZEN:], w_before[N_FROZEN:])


def test_pinned_design_constants() -> None:
    """设计稿 §三 钉死的量：旧行 0–9、每阶段 8 遍、EWC λ=100。"""
    assert list(OLD_ROWS) == list(range(0, N_FROZEN))
    assert EPOCHS == 8
    assert LAMBDA_EWC == 100.0


def test_answer_phase2_sees_only_the_saved_bundle(tmp_path) -> None:
    """阶段二只载入存盘。默认仍是一个进程跑完；不回放前 10。"""
    import inspect

    from chendong_exam_facts import _facts
    from chendong_n0_full_arch_train import _run_protocol, continue_answer_phase2
    from s5_vocab import build_vocab

    assert inspect.signature(_run_protocol).parameters["stop_after_phase1"].default is False
    rows = _facts()
    vocab = build_vocab([r["teach"] for r in rows])
    bundle = _run_protocol(
        0, vocab, rows[:10], rows[10:], "char", epochs=1, stop_after_phase1=True,
    )
    assert bundle["phase_done"] == 1
    ckpt = tmp_path / "phase1.pt"
    torch.save(bundle, ckpt)
    del bundle
    loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
    out = continue_answer_phase2(loaded, vocab, rows[:10], rows[10:])
    assert out["replayed_first_ten"] is False
    assert out["exam_first"] == loaded["exam_first"]
    assert set(out["six_checks"]) == {
        "T-INFO", "FAST-LIVE", "NG-LIVE", "WS-LIVE", "CONSOL-LIVE", "LOOP-LIVE", "all_six",
    }
