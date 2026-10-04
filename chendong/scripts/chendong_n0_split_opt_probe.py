#!/usr/bin/env python3
"""B10 独立优化器消融对照（设计稿第 12 条 · 独立读出归因第七刀）。

背景（承接 2026-10-04 六刀）：
- 已排除「B10 自身训练项」六项：阶段二 EWC、冻行、多头、Adam 状态、隔离反传、句后整理。
- 剩最后一刀：**给 B10 换一份独立优化器**——同一模块、同一份 CE，只把 B10 从
  stage1/b14/b15 的共享 Adam 里摘出来单开一份。若增益来自「独立参数块 + 自己的
  CE + 自己的优化器状态」这一组合，本刀应能把 baseline（6/1/7）挪向 ind（8/8/7）。

两臂（答案一律走 B10）：
- baseline：现在这条，B10 含在共享 Adam 里（train_b10_opt=None）
- b10_split：B10 从共享 Adam 摘出，单独一份 Adam（train_b10_opt=b10_opt）

从初值另起、8 epoch、种子 0/1/2、先教前 10 再教后 10（阶段二冻读出 0–9 行 + EWC λ=100）。
三个数前 10 / 后 10 / 再考前 10（满分 10）。不写检查点。不改 τ、λ。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from chendong_n0_ind_probe import (
    EPOCHS,
    K_LOOP,
    T_STEPS,
    _fisher,
    _hits,
    compare_vocab,
    split_stages,
)
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif

SEEDS = (0, 1, 2)
ARMS = (("baseline", False), ("b10_split", True))


def _build_split(seed, vocab, split: bool):
    device = torch.device("cpu")
    torch.manual_seed(seed)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=T_STEPS, beta=0.9, front="char")
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    rest = (
        list(stage1.syn.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters())
    )
    if split:
        opt = optim.Adam(rest, lr=3e-3, weight_decay=0.0)
        b10_opt = optim.Adam(b10.parameters(), lr=3e-3, weight_decay=0.0)
    else:
        opt = optim.Adam(rest + list(b10.parameters()), lr=3e-3, weight_decay=0.0)
        b10_opt = None
    return stage1, b6, b10, b14, b15, opt, b10_opt, device


def _teach(stage1, b6, b10, b14, b15, opt, b10_opt, device, rows, ewc) -> None:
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
                train_b10_opt=b10_opt,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, split: bool) -> dict:
    stage1, b6, b10, b14, b15, opt, b10_opt, device = _build_split(seed, vocab, split)

    _teach(stage1, b6, b10, b14, b15, opt, b10_opt, device, first, None)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, None, False, "front")

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(b10_opt if split else opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, b10_opt, device, second, ewc)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, None, False, "front")
    retest = _hits(stage1, b6, b10, b14, b15, device, first, None, False, "front")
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
    for name, split in ARMS:
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, split)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({"arm": name, "b10_split_opt": split, "seeds": seeds})
    path = OUTBOX / "n0-split-opt-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-split-opt-compare-v0",
        "note": "B10 独立优化器消融：同模块同 CE，只把 B10 从共享 Adam 摘出单开一份（train_b10_opt）。baseline=现在这条（B10 在共享 Adam）。答案一律走 B10。从初值另起、8 epoch、三种子、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点。",
        "answer_head": "b10",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "written_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
