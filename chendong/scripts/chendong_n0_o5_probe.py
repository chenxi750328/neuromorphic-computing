#!/usr/bin/env python3
"""O5 并排对照：少活动（慢核每拍 k-WTA）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 10 条（O5，2026-10-04 补写）：

- 「想让同时活动的单元更少」落在慢核（B5）脉冲上：每一拍只保留膜电位最高的 k 个单元发放，
  其余本拍置 0（k-WTA），不是一条改权规则。阈值 k 是本条新加的；**不动 B8 的 τ=0.15**。
- 8 拍里哪一步少放行 = 每一拍都在慢核出口做（不是只某一步）；外层 k_loop 不改。
- 指标：慢核每拍活动单元比例 = 活动单元数 /（样本×8拍×k_loop×64），在**考试**（teach=False）上量；
  三个数仍为前 10 / 后 10 / 再考前 10（满分 10）。

两臂：baseline（不抑制）与 o5（k 扫描 4/8/16/32）。从初值另起、8 epoch、三种子。
不写检查点。不改 τ、λ。先教前 10、再教后 10（阶段二冻读出 0–9 行）。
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
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))
KS = (4, 8, 16, 32)
T_STEPS = 8
K_LOOP = 6


def split_stages(rows):
    if len(rows) != 20:
        raise ValueError(len(rows))
    return rows[:10], rows[10:]


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _build(seed, vocab, keep_k):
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


def _hits(stage1, b6, b10, b14, b15, device, rows, keep_k) -> tuple[int, float]:
    """返回 (命中数, 平均慢核活动单元数/拍)。活动比例=活动单元数/(8拍×k_loop×64)。"""
    n = 0
    active_sum = 0.0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=K_LOOP, o5_keep_k=keep_k,
            )
        if int(out["final_logits"].argmax(dim=-1).item()) == int(rec["label"]):
            n += 1
        active_sum += float(out.get("o5_active_sum", 0.0))
    frac = active_sum / max(len(rows) * T_STEPS * K_LOOP * 64, 1)
    return n, frac


def _fisher(stage1, b6, b10, b14, b15, opt, device, rows, keep_k):
    named = ewc_named_params(stage1, b10, b14, b15, "char")
    fisher = {n: torch.zeros_like(p) for n, p in named.items()}
    for rec in rows:
        for p in named.values():
            p.grad = None
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=int(rec["label"]), teach=False, k_loop=K_LOOP, o5_keep_k=keep_k,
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


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, keep_k) -> None:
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
                o5_keep_k=keep_k,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, keep_k) -> dict:
    stage1, b6, b10, b14, b15, opt, device = _build(seed, vocab, keep_k)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, keep_k)
    exam1, frac1 = _hits(stage1, b6, b10, b14, b15, device, first, keep_k)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first, keep_k)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, keep_k)
    exam2, frac2 = _hits(stage1, b6, b10, b14, b15, device, second, keep_k)
    retest, _ = _hits(stage1, b6, b10, b14, b15, device, first, keep_k)
    return {
        "seed": seed,
        "keep_k": keep_k,
        "exam_first": exam1,
        "exam_second": exam2,
        "retest_first": retest,
        "active_frac_first": round(frac1, 4),
        "active_frac_second": round(frac2, 4),
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for keep_k in (None,) + KS:
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, keep_k)
            seeds.append(rec)
            print("keep_k=", keep_k, rec, flush=True)
        arms.append({"keep_k": keep_k, "seeds": seeds})
    path = OUTBOX / "n0-o5-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-o5-compare-v0",
        "note": f"O5：慢核每拍 k-WTA（按膜电位留 top-k，其余置 0），阈值 k 本条新加，不动 B8 τ=0.15。8拍每拍做，外层 k_loop=6 不改。指标含慢核活动单元比例（考试上量）。从初值另起、8 epoch、{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "written_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
