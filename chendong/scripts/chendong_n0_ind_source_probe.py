#!/usr/bin/env python3
"""独立读出：增益来自「答案取独立头」还是「旁边多一个独立头」？（推进面，非官方门）

背景（见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 12 条）：
- baseline（只有 B10）三种子均值 6.00/1.67/5.00。
- ind（多一个结构同 B10 的独立头、自己 Adam、不叠 EWC/不冻行，**答案取它**）8.00/8.00/7.00。
- 归因消融已排除「去 EWC/去冻行」这一解释（no_ewc_freeze 只有 6.00/2.67/3.67）。

还剩一个混淆没拆：ind 臂训练时**旁边一直有一个独立头在学**，那到底
  (A) 增益来自「答案取独立头」这个读出选择本身，B10 有没有这个邻居无所谓；还是
  (B) 那个独立头其实在**正则 / 帮到 B10**——即 B10 在有邻居时本也会变好。

本探针一次训练同时读两头（`run_outer_loop` 同时返回 `final_logits` 与 `ind_logits`），
所以训练配置与 ind 臂**逐值相同**，只多报一组 B10 的 accuracy：
  - `ind` 列：答案取独立头（应复现 8/8/7）
  - `b10_with_ind` 列：同一张网、答案改取 B10（对照 baseline 6/1.67/5）

判读：若 `b10_with_ind` ≈ baseline（6/1.67/5）→ 邻居对 B10 无帮助，增益严格属于
「答案取独立头」（A）；若 ≈ 8/8/7 → 独立头在正则 B10（B），接法含义不同。

从初值另起、8 epoch、种子 0/1/2、先教前 10 再教后 10（满分 10）。不写检查点。不改 τ/λ。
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
from chendong_n0_ind_probe import (
    EPOCHS,
    K_LOOP,
    SEEDS,
    _build,
    _fisher,
    _teach,
    compare_vocab,
    split_stages,
)
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_b4_latency import make_b5_lif

IND_INPUT = "front"


def _hits_both(stage1, b6, b10, b14, b15, device, rows, ind_head) -> tuple[int, int]:
    """一次前向同时数 B10 头与独立头各自答对了多少。"""
    b10_hits = 0
    ind_hits = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=K_LOOP, ind_head=ind_head, ind_input=IND_INPUT,
            )
        label = int(rec["label"])
        if int(out["final_logits"].argmax(dim=-1).item()) == label:
            b10_hits += 1
        if int(out["ind_logits"].argmax(dim=-1).item()) == label:
            ind_hits += 1
    return b10_hits, ind_hits


def _one(seed, first, second, vocab) -> dict:
    # 训练配置与 ind 臂逐值相同：use_ind=True，答案暂不用（读完两头后再判）。
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, True)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, IND_INPUT)
    f10_exam1, ind_exam1 = _hits_both(stage1, b6, b10, b14, b15, device, first, ind_head)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, IND_INPUT)
    f10_exam2, ind_exam2 = _hits_both(stage1, b6, b10, b14, b15, device, second, ind_head)
    f10_retest, ind_retest = _hits_both(stage1, b6, b10, b14, b15, device, first, ind_head)
    return {
        "seed": seed,
        "b10_with_ind": {"exam_first": f10_exam1, "exam_second": f10_exam2, "retest_first": f10_retest},
        "ind": {"exam_first": ind_exam1, "exam_second": ind_exam2, "retest_first": ind_retest},
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    seeds = []
    for seed in SEEDS:
        rec = _one(seed, first, second, vocab)
        seeds.append(rec)
        print(seed, rec, flush=True)
    path = OUTBOX / "n0-ind-source-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-ind-source-compare-v0",
        "note": "独立读出增益来源拆分：一次训练同时读 B10 头与独立头。b10_with_ind=同网改取 B10 当答案；"
                "ind=取独立头。训练配置与 ind 臂逐值相同（独立头自己 Adam、不叠 EWC/不冻行；B10 冻 0-9 行 + EWC λ=100）。"
                "从初值另起、8 epoch、种子 0/1/2、先教前10再教后10（满分10）。不写检查点。不改 τ/λ。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "written_at": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(),
        "seeds": seeds,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
