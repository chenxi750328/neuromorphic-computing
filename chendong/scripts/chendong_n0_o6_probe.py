#!/usr/bin/env python3
"""O6 并排对照：长新连接（B6 生长矩阵 G）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 11 条（O6，2026-10-04 补写）：

- 长到哪一块：B6 加一张与 Wf 同形的生长矩阵 G（默认 0），前向 s1@(Wf+G).T。
- 什么时候长：一条教句跑完外层后，用这句慢核脉冲计数 acc1 的新奇度（复用 B8 τ=0.15，不改）
  比过门才长：`nov>τ`。第一条无原型 → 判新。新连接写在 v 的 top-m 慢核单元两两之间。
- 怎么防爆：容量上限 cap（本条新加），只数 G 非零元素，到 cap 就不再长。

两臂：baseline（不长）与 o6（top_m=4, g0=0.1, cap=256）。从初值另起、8 epoch、种子 0/1/2、
先教前 10 再教后 10（阶段二冻读出 0–9 行 + EWC λ=100）。三个数前 10 / 后 10 / 再考前 10（满分 10）。
统计 G 非零连接数。不写检查点。不改 τ、λ。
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
from s5_o6_growth import O6Growth
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))
T_STEPS = 8
K_LOOP = 6
TOP_M = 4
G0 = 0.1
CAP = 256


def split_stages(rows):
    if len(rows) != 20:
        raise ValueError(len(rows))
    return rows[:10], rows[10:]


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _build(seed, vocab, grow):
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
    o6 = O6Growth(b6, tau=0.15, top_m=TOP_M, g0=G0, cap=CAP) if grow else None
    return stage1, b6, b10, b14, b15, opt, device, o6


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


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, o6) -> None:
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
                o6_growth=o6,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, grow) -> dict:
    stage1, b6, b10, b14, b15, opt, device, o6 = _build(seed, vocab, grow)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, o6)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first)
    grown1 = o6.n_nonzero() if o6 is not None else 0

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, o6)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second)
    retest = _hits(stage1, b6, b10, b14, b15, device, first)
    return {
        "seed": seed,
        "exam_first": exam1,
        "exam_second": exam2,
        "retest_first": retest,
        "grown_nonzero": (o6.n_nonzero() if o6 is not None else 0),
        "grown_nonzero_after_first": grown1,
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for name, grow in (("baseline", False), ("o6", True)):
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, grow)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({"arm": name, "seeds": seeds})
    # 默认 3 种子写原证据路径；扩样本时另写 -5seed，不覆盖旧证据。
    fname = "n0-o6-compare-latest.json" if len(SEEDS) == 3 else "n0-o6-compare-5seed.json"
    path = OUTBOX / fname
    path.write_text(json.dumps({
        "schema": "n0-o6-compare-v0",
        "note": f"O6：B6 生长矩阵 G（默认0，前向 Wf+G）；教句跑完用慢核脉冲计数 acc1 的新奇度（B8 τ=0.15 不改）比门才长，G 非零到 cap 封顶。top_m=4、g0=0.1、cap=256。从初值另起、8 epoch、{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "top_m": TOP_M, "g0": G0, "cap": CAP,
        "written_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
