#!/usr/bin/env python3
"""可编程工作区并排对照（设计稿第 16 条）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 16 条（2026-10-04 补写）：

- **和黑板 B9 不是同一块**：B9 竞争写+衰减释放+当拍广播；本工作区是显式寻址+持久+不衰减的
  M ∈ R^{N×64}（N=4），初值全 0，只有被显式写才变。
- 两个接口：写 `write(addr, vec64)`（覆盖写）、读 `read_mean()`（64 维均值）。
- **谁写**：8 拍里指定的两拍（t=0、t=3）各写当拍黑板广播 `r64_t`，地址 = t mod N。
- **谁读**：外层每个新步开头读 `read_mean()`，以固定系数 α=0.5 并进前提 q_k 后再进本步 8 拍。

两臂：baseline（无工作区，逐值等于现在这条）与 ws（N=4、写点 0/3、读 mean、α=0.5）。
工作区**每条样本新建**（一条样本一块工作记忆）。从初值另起、8 epoch、种子 0/1/2、先教前 10
再教后 10（阶段二冻读出 0–9 行 + EWC λ=100）。三个数前 10 / 后 10 / 再考前 10（满分 10）。
不写检查点。不改 τ、λ。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import (
    LAMBDA_EWC,
    ewc_named_params,
    zero_frozen_b10_moments,
)
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop, wh_cap_bce
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_program_workspace import ProgrammableWorkspace
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))
T_STEPS = 8
K_LOOP = 6
WS_N_REG = 4
WS_WRITE_TICKS = (0, 3)
WS_ALPHA = 0.5


def split_stages(rows):
    if len(rows) != 20:
        raise ValueError(len(rows))
    return rows[:10], rows[10:]


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _build(seed, vocab):
    device = torch.device("cpu")
    torch.manual_seed(seed)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=T_STEPS, beta=0.9, front="char")
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    params = (
        list(stage1.syn.parameters())
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters())
    )
    opt = optim.Adam(params, lr=3e-3, weight_decay=0.0)
    return stage1, b6, b10, b14, b15, opt, device


def _ws(use_ws):
    return ProgrammableWorkspace(WS_N_REG, 64) if use_ws else None


def _hits(stage1, b6, b10, b14, b15, device, rows, use_ws) -> int:
    n = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=K_LOOP,
                workspace=_ws(use_ws),
                ws_read_alpha=WS_ALPHA,
            )
        if int(out["final_logits"].argmax(dim=-1).item()) == int(rec["label"]):
            n += 1
    return n


def _fisher(stage1, b6, b10, b14, b15, opt, device, rows):
    named = ewc_named_params(stage1, b10, b14, b15, "char")
    fisher = {n: torch.zeros_like(p) for n, p in named.items()}
    for rec in rows:
        for p in named.values():
            p.grad = None
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=int(rec["label"]), teach=False, k_loop=K_LOOP,
        )
        loss = F.cross_entropy(out["final_logits"], torch.tensor([int(rec["label"])]))
        bce = wh_cap_bce(v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9))
        if bce is not None:
            loss = loss + bce
        loss.backward()
        for n, p in named.items():
            if p.grad is not None:
                fisher[n] = fisher[n] + p.grad.detach() ** 2
    for n in fisher:
        fisher[n] = fisher[n] / max(len(rows), 1)
    theta = {n: p.detach().clone() for n, p in named.items()}
    opt.zero_grad(set_to_none=True)
    return fisher, theta, named


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, use_ws) -> None:
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            write_log: list[dict] = []
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=K_LOOP,
                train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                write_log=write_log, wh_cap_supervise=True, ewc=ewc,
                workspace=_ws(use_ws), ws_read_alpha=WS_ALPHA,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, use_ws) -> dict:
    stage1, b6, b10, b14, b15, opt, device = _build(seed, vocab)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, use_ws)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, use_ws)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, use_ws)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, use_ws)
    retest = _hits(stage1, b6, b10, b14, b15, device, first, use_ws)
    return {
        "seed": seed,
        "exam_first": exam1,
        "exam_second": exam2,
        "retest_first": retest,
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for name, use_ws in (("baseline", False), ("ws", True)):
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, use_ws)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({"arm": name, "seeds": seeds})
    path = OUTBOX / "n0-workspace-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-workspace-compare-v0",
        "note": f"可编程工作区：与 B9 不同块（显式寻址+持久+不衰减的 M∈R^{{4×64}}）。写点=8拍 t=0/3 各写当拍广播 r64，地址=t mod 4；读点=外层每步开头 read_mean，α=0.5 并进前提 q_k。两臂 baseline vs ws。工作区每样本新建。从初值另起、8 epoch、{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点。不改 τ/λ。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "ws_n_reg": WS_N_REG,
        "ws_write_ticks": list(WS_WRITE_TICKS),
        "ws_alpha": WS_ALPHA,
        "written_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
