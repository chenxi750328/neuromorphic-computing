#!/usr/bin/env python3
"""独立读出增益的归因消融（推进面，非官方门）。

背景：备选 16 条里「独立读出」（设计稿第 12 条）是最强推进面正结果——
三种子均值 baseline 6.0/1.67/5.0 → ind 8.0/8.0/7.0。但该臂同时改了两件事：
  ① 换了一个结构与 B10 相同、但**不叠 EWC、不冻行**的独立头当答案；
  ② 阶段二仍对 B10 冻 0–9 行 + EWC λ=100。
所以「增益来自头独立本身」还是「来自答案头不再被 EWC/冻行绑住」**没拆开**。

本探针只拆这一件事：**答案一律走 B10 头**（回到现在这条读出），只切换阶段二
是否施加 EWC、是否冻 0–9 行。四臂：
  - baseline        ：EWC λ=100 + 冻行（复刻现在这条，取 6.0/1.67/5.0 作对照）
  - no_ewc_freeze   ：不 EWC、不冻行
  - no_freeze_only  ：EWC λ=100、不冻行
  - no_ewc_only     ：不 EWC、冻行

判读：若 no_ewc_freeze ≈ ind（8.0/8.0/7.0），则瓶颈是 EWC/冻行、头独立无关；
若 ≈ baseline，则关键在「头独立」本身。其余全同：从初值另起、8 epoch、种子
0/1/2、先教前 10 再教后 10。不写检查点。不改 τ、不改 λ（λ 仅在消融臂里置 0）。
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from chendong_n0_ind_probe import (
    EPOCHS,
    SEEDS,
    _build,
    _fisher,
    _hits,
    _teach,
    compare_vocab,
    split_stages,
)

# 答案一律走 B10 头：use_ind=False。
USE_IND = False
IND_INPUT = "front"


def _one(seed, first, second, vocab, use_ewc: bool, use_freeze: bool) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, USE_IND)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, IND_INPUT)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, USE_IND, IND_INPUT)

    ewc = None
    if use_ewc:
        fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
        ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    if use_freeze:
        b10.freeze_fc_rows(range(0, 10))
        zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, IND_INPUT)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, ind_head, USE_IND, IND_INPUT)
    retest = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, USE_IND, IND_INPUT)
    return {
        "seed": seed,
        "exam_first": exam1,
        "exam_second": exam2,
        "retest_first": retest,
    }


ARMS = (
    # (名字, 是否 EWC, 是否冻 0–9 行)
    ("baseline", True, True),
    ("no_ewc_freeze", False, False),
    ("no_freeze_only", True, False),
    ("no_ewc_only", False, True),
)


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for name, use_ewc, use_freeze in ARMS:
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, use_ewc, use_freeze)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({
            "arm": name,
            "use_ewc": use_ewc,
            "use_freeze": use_freeze,
            "seeds": seeds,
        })
    path = OUTBOX / "n0-ewc-ablation-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-ewc-ablation-compare-v0",
        "note": "独立读出增益归因消融：答案一律走 B10 头（use_ind=False），只切阶段二是否 EWC/冻行。"
                "baseline=EWC+冻行；no_ewc_freeze=都不；no_freeze_only=EWC不冻；no_ewc_only=不EWC冻。"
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
