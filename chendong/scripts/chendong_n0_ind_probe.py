#!/usr/bin/env python3
"""独立读出并排对照（设计稿第 12 条）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 12 条（2026-10-04 补写）：

- 头有几个：一个独立读出头，结构与 B10Readout 相同（64→20 线性 + LIF2）。
- 接哪个 64 维：接 **B3 前端电流 v64**（不是黑板广播 r64）。
- 哪一拍读：8 拍里**每一拍**都读（沿用 B10 的节奏），累计脉冲计数。
- 外层停下来用哪个头的分数当答案：**用独立头的分数**（本臂）；baseline 用 B10。

两臂：baseline（现在这条 B10）与 ind（多一个独立头接前端电流、自己 Adam、无 EWC/无冻行，答案取它）。
从初值另起、8 epoch、种子 0/1/2、先教前 10 再教后 10（阶段二冻读出 0–9 行 + EWC λ=100）。
三个数前 10 / 后 10 / 再考前 10（满分 10）。不写检查点。不改 τ、λ。
"""
from __future__ import annotations

import json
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
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = (0, 1, 2)
T_STEPS = 8
K_LOOP = 6


def split_stages(rows):
    if len(rows) != 20:
        raise ValueError(len(rows))
    return rows[:10], rows[10:]


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _build(seed, vocab, use_ind):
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
    ind_head = B10Readout() if use_ind else None
    ind_opt = optim.Adam(ind_head.parameters(), lr=3e-3, weight_decay=0.0) if use_ind else None
    return stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt


def _hits(stage1, b6, b10, b14, b15, device, rows, ind_head, use_ind, ind_input) -> int:
    n = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=K_LOOP, ind_head=ind_head, ind_input=ind_input,
            )
        logits = out["ind_logits"] if use_ind else out["final_logits"]
        if int(logits.argmax(dim=-1).item()) == int(rec["label"]):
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


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, ind_head, ind_opt, ind_input) -> None:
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
                ind_head=ind_head, ind_opt=ind_opt, ind_input=ind_input,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, use_ind, ind_input) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, use_ind)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, ind_input)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, ind_input)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, ind_input)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, ind_head, use_ind, ind_input)
    retest = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, ind_input)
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
    # baseline=现在这条；ind=独立头接 B3 前端电流；ind_r64=独立头接黑板广播（分离「头独立」与「读前端」）。
    for name, use_ind, ind_input in (
        ("baseline", False, "front"),
        ("ind", True, "front"),
        ("ind_r64", True, "r64"),
    ):
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, use_ind, ind_input)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({"arm": name, "ind_input": ind_input, "seeds": seeds})
    path = OUTBOX / "n0-ind-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-ind-compare-v0",
        "note": "独立读出：结构与 B10 相同、自己 Adam、无 EWC/无冻行，答案取独立头。ind 接 B3 前端电流 v64；ind_r64 接黑板广播 r64（对照，分离「头独立」与「读前端」）。baseline=现在这条 B10。从初值另起、8 epoch、三种子、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "written_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
