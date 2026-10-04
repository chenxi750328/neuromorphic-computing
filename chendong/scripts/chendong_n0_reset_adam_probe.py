#!/usr/bin/env python3
"""独立读出：增益是不是仅仅「Adam 状态新鲜」？（推进面，非官方门）

已排除的解释（见设计稿第 12 条）：
  ① 去 EWC/去冻行（消融四臂：no_ewc_only 与 baseline 逐值相同；掀冻行只抬后10 到 3.0）；
  ② 「多一个头」的正则（来源拆分：b10_with_ind 逐种子与 baseline 完全一致）。
且 `ind_input="r64"` 与 `ind`（读前端 v64）逐值相同 —— **同结构、同输入（r64）** 时独立头仍赢。
所以差额只剩「模块/优化器身份」这一项，其中 B10 与独立头最大的不同是：
  B10 的 Adam 状态**和 stage1/b14/b15 共享、且带着阶段一的历史**；独立头有**自己的、新鲜的 Adam**。

本探针直接切这一刀：答案一律走 B10 头，**阶段二开头把 B10 的参数从共享优化器里
重置成新鲜状态**（pop 掉 exp_avg/exp_avg_sq/step），两臂：
  - reset_adam_ewc_freeze：重置 Adam、保留冻结 0–9 行 + EWC λ=100；
  - reset_adam_plain：重置 Adam、不冻结、不 EWC。

判读：若某一臂 ≈ ind（8/8/7）→ 增益就是「Adam 状态新鲜」；若仍 ≈ baseline（6/1.67/5）
→ 不是状态新鲜，而在更深的「独立模块/梯度路径」本身。从初值另起、8 epoch、种子
0/1/2、先教前 10 再教后 10（满分 10）。不写检查点。不改 τ/λ。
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

USE_IND = False  # 答案一律走 B10 头
IND_INPUT = "front"


def _reset_b10_adam(opt, b10) -> None:
    """把 B10 的参数从共享优化器里清成新鲜状态（下次 step 重新初始化动量）。

    只动 B10 的 state，不动 stage1/b14/b15 的动量——本臂要切的正是「B10 这份动量
    是否带着阶段一历史」，不牵扯别的块。
    """
    for p in b10.parameters():
        opt.state.pop(p, None)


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
    # 本探针的核心一刀：阶段二开头重置 B10 的 Adam 状态。
    _reset_b10_adam(opt, b10)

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
    # (名字, 是否 EWC, 是否冻 0–9 行) —— 一律重置 B10 的 Adam
    ("reset_adam_ewc_freeze", True, True),
    ("reset_adam_plain", False, False),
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
            "reset_b10_adam_at_stage2": True,
            "seeds": seeds,
        })
    path = OUTBOX / "n0-reset-adam-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-reset-adam-compare-v0",
        "note": "独立读出增益是否=「Adam 状态新鲜」：答案走 B10 头，阶段二开头重置 B10 的 Adam state。"
                "reset_adam_ewc_freeze=重置+冻行+EWC；reset_adam_plain=重置+不冻+不EWC。"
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
