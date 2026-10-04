#!/usr/bin/env python3
"""独立头「初值克隆」对照（设计稿第 12 条 · 独立读出归因第八刀 · 收口）。

背景（承接 2026-10-04 七刀）：
- 已排除 B10 自身训练项七项：EWC、冻行、多头、Adam 态、隔离反传、句后整理、独立优化器。
- 剩下与 ind 的唯一未测差异=**那块参数本身的身份/初值**：ind 是 B10Readout()
  在 b10/b14/b15 之后新建、未重设种子，故吃**不同 RNG 初值**的一个独立实例。

本刀一刀定性：把 ind 头在训练前用 **b10 的初始权重克隆**（同结构、同初值），再照原
协议单独训练。判据：
- 仍 8/8/7 → 机制在「**训练隔离**」（两块参数各自更新、互不干扰）
- 掉回 6/1/7 → 机制在「**初值**」（换一组初值就能到 8/8/7）

三臂（答案取谁见下）：
- baseline：B10 答案（现在这条）
- ind：原独立头（独立初值、答案取独立头）——复现核验
- ind_clone：独立头用 b10 初始权重克隆（答案取独立头）

从初值另起、8 epoch、种子 0/1/2、先教前 10 再教后 10（阶段二冻读出 0–9 行 + EWC λ=100）。
三个数前 10 / 后 10 / 再考前 10（满分 10）。不写检查点。不改 τ、λ。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from chendong_n0_ind_probe import (
    EPOCHS,
    K_LOOP,
    _build,
    _fisher,
    _hits,
    _teach,
    compare_vocab,
    split_stages,
)

SEEDS = (0, 1, 2)
# (臂名, 是否用独立头当答案, 是否把 b10 初始权重克隆进独立头)
ARMS = (
    ("baseline", False, False),
    ("ind", True, False),
    ("ind_clone", True, True),
)


def _one(seed, first, second, vocab, use_ind: bool, clone_init: bool) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, use_ind)
    if use_ind and clone_init:
        # 同结构同初值：把 b10 此刻（训练前）的权重灌进独立头。
        ind_head.load_state_dict(b10.state_dict())

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, "front")
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, "front")

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, "front")
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, ind_head, use_ind, "front")
    retest = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, "front")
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
    for name, use_ind, clone_init in ARMS:
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, use_ind, clone_init)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({
            "arm": name,
            "ind_answer": use_ind,
            "clone_init": clone_init,
            "seeds": seeds,
        })
    path = OUTBOX / "n0-ind-clone-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-ind-clone-compare-v0",
        "note": "独立头初值克隆收口：ind_clone 把 b10 训练前权重灌进独立头（同结构同初值），其余与 ind 全同。仍 8/8/7 -> 机制在训练隔离；掉回 6/1/7 -> 机制在初值。答案一律取独立头（baseline 取 B10）。从初值另起、8 epoch、三种子、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点。",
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
