#!/usr/bin/env python3
"""主路径「隔离 B10 反传路径」能否复现独立读出的增益？（推进面，非官方门）

背景（设计稿第 12 条）：独立头（结构同 B10、自己 Adam、读 detach 输入）三种子
8/8/7、5 种子 7.8/8.2/7.2，稳定高于 baseline 6.0/1.67/5.0。三步归因已排除
「阶段二正则 / 多一个头 / 优化器状态」，锁定在**独立参数块 + 隔离梯度路径**
（独立头读 detach 输入，读出损失不回灌上游）。设计稿预登记的下一刀正是：
**让 B10 在同一张网上也走 detach 读出路径**，看能否不加重头就复现增益。

本探针只切这一个开关（核心新增 `isolate_b10_input`，默认 False=行为不变）：答案仍走
B10 头，`isolate_b10_input=True` 时喂给 B10 的 r64 先 detach——B10 自己照常更新
（fc 梯度来自损失对 fc 的直接依赖），只切断它对 B6/前端的那一支反传。三臂：
  - baseline            ：B10、冻 0–9 行 + EWC、不隔离（复刻现在这条）；
  - b10_isolate         ：B10、冻 0–9 行 + EWC、隔离输入；
  - b10_isolate_nofreeze：B10、不冻行 + EWC、隔离输入。

判读：若某臂 ≈ ind（8/8/7）→ 隔离本身足够、可不加重头修主路径；若仍 ≈ baseline
（6/1.67/5）→ 隔离不够，还需独立参数块/优化器。从初值另起、8 epoch、种子 0/1/2、
先教前 10 再教后 10（满分 10）。不写检查点。不改 τ/λ。
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from chendong_n0_ind_probe import _build, _fisher, compare_vocab, split_stages
from s5_arch_blackboard import Blackboard
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import K_LOOP, run_outer_loop
from s5_b4_latency import make_b5_lif

EPOCHS = 8
SEEDS = (0, 1, 2)
ALL_ROWS = (0, 10)  # 冻 0–9 行


def _hits(stage1, b6, b10, b14, b15, device, rows, isolate: bool) -> int:
    n = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=K_LOOP, isolate_b10_input=isolate,
            )
        if int(out["final_logits"].argmax(dim=-1).item()) == int(rec["label"]):
            n += 1
    return n


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, isolate: bool) -> None:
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
                isolate_b10_input=isolate,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, isolate: bool, use_freeze: bool) -> dict:
    stage1, b6, b10, b14, b15, opt, device, _ind, _indopt = _build(seed, vocab, False)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, isolate)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, isolate)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    if use_freeze:
        b10.freeze_fc_rows(range(*ALL_ROWS))
        zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, isolate)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, isolate)
    retest = _hits(stage1, b6, b10, b14, b15, device, first, isolate)
    return {"seed": seed, "exam_first": exam1, "exam_second": exam2, "retest_first": retest}


ARMS = (
    # (名字, 是否隔离 B10 输入, 是否冻 0–9 行)
    ("baseline", False, True),
    ("b10_isolate", True, True),
    ("b10_isolate_nofreeze", True, False),
)


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for name, isolate, use_freeze in ARMS:
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, isolate, use_freeze)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({
            "arm": name,
            "isolate_b10_input": isolate,
            "use_freeze": use_freeze,
            "seeds": seeds,
        })
    path = OUTBOX / "n0-isolate-b10-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-isolate-b10-compare-v0",
        "note": "主路径隔离 B10 反传路径对照：答案走 B10，isolate_b10_input=True 时喂 B10 的 r64 先 detach。"
                "baseline=不隔离+冻行+EWC；b10_isolate=隔离+冻行+EWC；b10_isolate_nofreeze=隔离+不冻行+EWC。"
                "从初值另起、8 epoch、种子0/1/2、先教前10再教后10（满分10）。不写检查点。不改 τ/λ。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "answer_head": "b10",
        "written_at": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
