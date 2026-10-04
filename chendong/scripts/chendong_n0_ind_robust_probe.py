#!/usr/bin/env python3
"""独立读出 + 主路径部分修复：5 种子稳健性复核（推进面，非官方门）。

评审材料（docs/ops/备选16条_推进面一页_评审_V0.md）把「独立读出」列为最强正结果，
但明写弱点=**3 种子、20 题太小**。本探针只加种子（seed 0–4，共 5 个），不引入任何
新机制、不改任何已批常数，用来回答「这条差是不是种子噪声」。

三臂（其余全同：从初值另起、8 epoch、先教前 10 再教后 10、满分 10）：
  - baseline        ：现在这条（B10 头、阶段二冻 0–9 行 + EWC λ=100）；
  - no_freeze       ：B10 头、阶段二**不冻行**但保留 EWC（主路径的部分修复候选）；
  - ind             ：独立头（结构同 B10、自己 Adam、不叠 EWC/不冻行）、答案取它。

判读：看三臂在 5 个种子上的**逐种子**排序是否与三种子时一致；若 `ind` 逐种子稳定高于
另两臂、且 `no_freeze` 稳定高于 baseline，则结论不是种子噪声。不写检查点。不改 τ/λ。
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
    _build,
    _fisher,
    _hits,
    _teach,
    compare_vocab,
    split_stages,
)

SEEDS_5 = (0, 1, 2, 3, 4)


def _one(seed, first, second, vocab, use_ind: bool, use_freeze: bool) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, use_ind)
    ind_input = "front"

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, ind_input)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, ind_input)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    if use_freeze:
        b10.freeze_fc_rows(range(0, 10))
        zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, ind_input)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, ind_head, use_ind, ind_input)
    retest = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, ind_input)
    return {"seed": seed, "exam_first": exam1, "exam_second": exam2, "retest_first": retest}


ARMS = (
    # (名字, 是否独立头, 是否冻 0–9 行)
    ("baseline", False, True),
    ("no_freeze", False, False),
    ("ind", True, False),
)


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for name, use_ind, use_freeze in ARMS:
        seeds = []
        for seed in SEEDS_5:
            rec = _one(seed, first, second, vocab, use_ind, use_freeze)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({
            "arm": name,
            "use_ind": use_ind,
            "use_freeze": use_freeze,
            "seeds": seeds,
        })
    path = OUTBOX / "n0-ind-robust-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-ind-robust-compare-v0",
        "note": "独立读出/主路径部分修复 5 种子稳健性复核：baseline=冻行+EWC；no_freeze=B10头不冻行(留EWC)；"
                "ind=独立头(答案取它)。从初值另起、8 epoch、种子 0-4、先教前10再教后10（满分10）。不写检查点。不改 τ/λ。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "seeds": list(SEEDS_5),
        "written_at": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
