#!/usr/bin/env python3
"""静默突触并排对照（设计稿第 13 条）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 13 条（2026-10-04 补写）：

- 长在字表 B2a：阶段二首次出现的字，其字突触行=新突触。
- 静默：新行前向照常，梯度清 0（权重冻结），不参与学习。
- 唤醒：该字在教句中出现达到 k_wake 次后解锁。

两臂：baseline（不静默）与 silent（k_wake=3）。从初值另起、8 epoch、种子 0/1/2、
先教前 10 再教后 10（阶段二冻读出 0–9 行 + EWC λ=100）。三个数前 10 / 后 10 / 再考前 10（满分 10）。
统计静默行数。不写检查点。不改 τ、λ。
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
from s5_silent_syn import SilentSynapses, chars_of
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))
T_STEPS = 8
K_LOOP = 6
K_WAKE = 3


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


def _hits(stage1, b6, b10, b14, b15, device, rows) -> int:
    n = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=K_LOOP,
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


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, silent) -> None:
    for _epoch in range(EPOCHS):
        for rec in rows:
            if silent is not None:
                silent.observe(rec["teach"])
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            write_log: list[dict] = []
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=K_LOOP,
                train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                write_log=write_log, wh_cap_supervise=True, ewc=ewc,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, use_silent) -> dict:
    stage1, b6, b10, b14, b15, opt, device = _build(seed, vocab)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, None)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    silent = None
    n_silent = 0
    if use_silent:
        seen = set()
        for rec in first:
            seen |= chars_of(rec["teach"])
        silent = SilentSynapses(stage1, k_wake=K_WAKE)
        n_silent = silent.silent_new(seen, [r["teach"] for r in second])

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, silent)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second)
    retest = _hits(stage1, b6, b10, b14, b15, device, first)
    return {
        "seed": seed,
        "exam_first": exam1,
        "exam_second": exam2,
        "retest_first": retest,
        "n_silent_rows": n_silent,
        "n_silent_after": (silent.n_silent if silent is not None else 0),
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for name, use_silent in (("baseline", False), ("silent", True)):
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, use_silent)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({"arm": name, "seeds": seeds})
    # 默认 3 种子写原证据路径；扩样本时另写 -5seed，不覆盖旧证据。
    fname = "n0-silent-compare-latest.json" if len(SEEDS) == 3 else "n0-silent-compare-5seed.json"
    path = OUTBOX / fname
    path.write_text(json.dumps({
        "schema": "n0-silent-compare-v0",
        "note": f"静默突触：字表 B2a 里阶段二首见的字，其行初为静默（前向照常、梯度清0），教句中出现达 k_wake=3 次后唤醒。baseline=不静默。从初值另起、8 epoch、{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点，不动 τ。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "k_wake": K_WAKE,
        "written_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
