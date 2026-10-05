#!/usr/bin/env python3
"""从初值另起：现在这条和 O8 并排。不写检查点。

基线：一句结束才做一次交叉熵。
O8：8 拍里每一拍对累计脉冲做交叉熵，立刻更新，拍间截断。句末不再另做交叉熵。
EWC 和停机的二元交叉熵仍是每一句一次。λ 不改。
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import (
    LAMBDA_EWC,
    _fresh_same_arch,
    ewc_named_params,
)
from s5_arch_blackboard import Blackboard
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import run_outer_loop, wh_cap_bce
from s5_b4_latency import make_b5_lif
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))
# 臂：(名字, online_ce)。基线句末一次交叉熵；o8 每拍一次、拍间截断。
ARMS = (("baseline", False), ("o8", True))


def split_stages(rows):
    """先教前 10 条，再教后 10 条。考卷就是这 20 条。"""
    if len(rows) != 20:
        raise ValueError(len(rows))
    return rows[:10], rows[10:]


def compare_vocab(rows):
    """对照用的词表只有教学句。考句里多出来的字不建行。"""
    return build_vocab([r["teach"] for r in rows])


def _hits(stage1, b6, b10, b14, b15, device, rows) -> int:
    n = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=6,
            )
        if int(out["final_logits"].argmax(dim=-1).item()) == int(rec["label"]):
            n += 1
    return n


def _fisher(stage1, b6, b10, b14, b15, opt, device, rows):
    named = ewc_named_params(stage1, b10, b14, b15, "char")
    fisher = {n: torch.zeros_like(p) for n, p in named.items()}
    for rec in rows:
        for p in named.values():
            p.grad = None
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
            y=int(rec["label"]), teach=False, k_loop=6,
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


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, online_ce: bool, ewc=None) -> None:
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            n_log = 0
            write_log: list[dict] = []
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=6,
                train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                write_log=write_log, wh_cap_supervise=True,
                ewc=ewc, online_ce=online_ce,
            )
            consolidate_sentence(b6, b10, bb, write_log[n_log:])


def _one(seed: int, first, second, vocab, online_ce: bool) -> dict:
    stage1, b6, b10, b14, b15, opt, _opt_wh, device = _fresh_same_arch(seed, vocab, "char")
    _teach(stage1, b6, b10, b14, b15, opt, device, first, online_ce)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first)
    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    b10.freeze_fc_rows(range(0, 10))
    b10.zero_frozen_adam_moments(opt)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    _teach(stage1, b6, b10, b14, b15, opt, device, second, online_ce, ewc)
    return {
        "seed": seed,
        "online_ce": online_ce,
        "exam_first": exam1,
        "exam_second": _hits(stage1, b6, b10, b14, b15, device, second),
        "retest_first": _hits(stage1, b6, b10, b14, b15, device, first),
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for name, online_ce in ARMS:
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, online_ce)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({"arm": name, "seeds": seeds})
    # 默认 3 种子写日期文件（保留原证据路径）；扩样本时另写 -latest 以免覆盖。
    fname = "n0-o8-compare-20261001.json" if len(SEEDS) == 3 else "n0-o8-compare-latest.json"
    path = OUTBOX / fname
    path.write_text(json.dumps({
        "schema": "n0-o8-compare-v0",
        "note": f"从初值另起。词表只有教学句。8 epoch，{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）。基线句末一次交叉熵。O8 每拍一次，截断长度 1，句末不再交叉熵。EWC 每句一次，λ=100。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
