#!/usr/bin/env python3
"""句后整理（consolidate_sentence）消融对照（设计稿第 12 条 · 独立读出归因第五刀）。

背景（承接 2026-10-04 四刀 + 主路径隔离对照）：
- 已排除：阶段二 EWC λ=100（删了不动任何数）、冻行（掀了只抬后10到 2.67–3.00）、
  「多一个头」（同网改取 B10 逐种子与 baseline 一字不差）、「Adam 状态新鲜」（重置更差）、
  「单独隔离 B10 反传路径」（b10_isolate 远达不到 ind 8/8/7）。
- 剩下真正只属于 B10、而独立头从不吃的一步是 `consolidate_sentence`：每句教完，
  对 B10 整份读出做 KL 自蒸馏——期间会**临时解冻**被冻结的第 0–9 行（`unfreeze_fc_rows`），
  做完再挂回。独立头从不走这一步。

本探针：**同配置、同种子，只切句后整理这个开关**，看 B10 的三数会不会因此从
baseline（6/1/7）挪向 ind（8/8/7）。
- baseline：现在这条（B10 答案，句后整理 ON）
- noconsol：同配置，句后整理 OFF（不调 consolidate_sentence）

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
    compare_vocab,
    split_stages,
)
from s5_arch_blackboard import Blackboard
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif

SEEDS = (0, 1, 2)
ARMS = (("baseline", True), ("noconsol", False))


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, consolidate: bool) -> None:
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
            )
            if consolidate:
                consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, consolidate: bool) -> dict:
    stage1, b6, b10, b14, b15, opt, device, _ind_head, _ind_opt = _build(
        seed, vocab, use_ind=False
    )

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, consolidate)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, None, False, "front")

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, consolidate)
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
    for name, consolidate in ARMS:
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, consolidate)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({"arm": name, "consolidate": consolidate, "seeds": seeds})
    path = OUTBOX / "n0-consol-ablation-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-consol-ablation-compare-v0",
        "note": "句后整理消融：同配置同种子，只切 consolidate_sentence 开关（该步会临时解冻冻结行做 KL 自蒸馏，独立头从不走）。baseline=现在这条；noconsol=关句后整理。答案一律走 B10。从初值另起、8 epoch、三种子、先教前10再教后10、阶段二冻读出0-9行、λ=100。不写检查点。",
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
