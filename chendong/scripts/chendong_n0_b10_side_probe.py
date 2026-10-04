#!/usr/bin/env python3
"""B10「读出头训练域」对照（设计稿第 12 条 · 独立读出归因第九刀 · 残差收口）。

背景（承接 2026-10-04 八刀）：
- 八刀后最小充分条件=「另起一个读出、它只吃自己那份 CE、答案取它」。
- **残差**：为何同样单开优化器的 B10（`b10_split` 6/1/7）到不了 ind 的 8/8/7？
  两候选：① ind 头那块训练**完全不回灌主路径**（B10 的 CE 会把梯度顺 r64 送回 b6/前端）；
  ② ind 是**另起的一份参数实例**。

本刀隔离候选 ①：给 B10 同时上「单开优化器（train_b10_opt）」+「切断读出反传（isolate_b10_input=True）」，
使 B10 也落在「只吃自己那份 CE、CE 不回灌主路径」的 ind 同款训练域，但**复用 B10 模块身份**。
判据：
- 若 → 8/8/7：残差=**训练域解耦**（不必另起实例）
- 若仍 6/1/7：残差落在**另起实例**本身

两臂（答案一律走 B10）：
- baseline：现在这条（B10 在共享 Adam、读出反传不切）
- b10_side：B10 单开 Adam + 读出反传切断

从初值另起、8 epoch、种子 0/1/2、先教前 10 再教后 10（阶段二冻读出 0–9 行 + EWC λ=100）。
三个数前 10 / 后 10 / 再考前 10（满分 10）。不写检查点。不改 τ、λ。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from chendong_n0_ind_probe import (
    EPOCHS,
    K_LOOP,
    _fisher,
    _hits,
    compare_vocab,
    split_stages,
)
from chendong_n0_split_opt_probe import _build_split
from s5_arch_blackboard import Blackboard
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif

SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))
# (臂名, 是否 B10 单开优化器, 是否切断读出反传)
ARMS = (
    ("baseline", False, False),
    ("b10_side", True, True),
)


def _teach(stage1, b6, b10, b14, b15, opt, b10_opt, device, rows, ewc, isolate: bool) -> None:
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
                train_b10_opt=b10_opt, isolate_b10_input=isolate,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, split: bool, isolate: bool) -> dict:
    stage1, b6, b10, b14, b15, opt, b10_opt, device = _build_split(seed, vocab, split)

    _teach(stage1, b6, b10, b14, b15, opt, b10_opt, device, first, None, isolate)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, None, False, "front")

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(b10_opt if split else opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, b10_opt, device, second, ewc, isolate)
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
    for name, split, isolate in ARMS:
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, split, isolate)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({
            "arm": name,
            "b10_split_opt": split,
            "isolate_b10_input": isolate,
            "seeds": seeds,
        })
    path = OUTBOX / "n0-b10-side-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-b10-side-compare-v0",
        "note": f"B10 读出头训练域对照：b10_side=B10 单开 Adam + 读出反传切断（ind 同款训练域、复用 B10 模块身份）。到 8/8/7 -> 残差=训练域解耦；仍 6/1/7 -> 残差落在另起实例。答案一律走 B10。从初值另起、8 epoch、{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点。",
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
