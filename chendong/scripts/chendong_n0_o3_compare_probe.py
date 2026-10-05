#!/usr/bin/env python3
"""从初值另起：现在这条和 O3 并排。不写检查点。

O3：慢部分（B1a–B5 前端+慢核、B6 快层、B10 读出、B14/B15 外层）整段冻住，
新加一张**与读出并联的全 0 快层**（零初始化），后 10 条只改这一张。

设计里点名的缺口「这块乘哪一个 64 维」本脚本用两臂实测：
  o3_r64 = 乘读出自己在读的广播向量 r64（与 B10 并联的自然读法）
  o3_s1  = 乘慢核本拍脉冲计数 s1

基线：现行口径（前 10 正常训、冻旧行+EWC 学后 10）。三种子，满分 10。
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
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


def split_stages(rows):
    if len(rows) != 20:
        raise ValueError(len(rows))
    return rows[:10], rows[10:]


def compare_vocab(rows):
    """对照用的词表只有教学句。考句里多出来的字不建行。"""
    return build_vocab([r["teach"] for r in rows])


def _hits(stage1, b6, b10, b14, b15, device, rows, o3_layer=None, o3_input="r64") -> int:
    n = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=6,
                o3_layer=o3_layer, o3_input=o3_input,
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


def _teach_slow(stage1, b6, b10, b14, b15, opt, device, rows, ewc=None) -> None:
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            write_log: list[dict] = []
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=6,
                train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                write_log=write_log, wh_cap_supervise=True, ewc=ewc,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _teach_o3(stage1, b6, b10, b14, b15, o3, opt_o3, device, rows, o3_input="r64", restore=None) -> None:
    """慢部分已冻。只给并联全 0 快层反传（句末一次交叉熵）。

    restore：给了就在每步反传+更新后回写旧类行（冻行）。
    """
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=6,
                train_wp_opt=opt_o3, train_wh_opt=None, update_wg=False,
                wh_cap_supervise=False,
                o3_layer=o3, o3_input=o3_input,
            )
            if restore is not None:
                restore()


def _one_baseline(seed, first, second, vocab) -> dict:
    stage1, b6, b10, b14, b15, opt, _opt_wh, device = _fresh_same_arch(seed, vocab, "char")
    _teach_slow(stage1, b6, b10, b14, b15, opt, device, first)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first)
    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    b10.freeze_fc_rows(range(0, 10))
    b10.zero_frozen_adam_moments(opt)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    _teach_slow(stage1, b6, b10, b14, b15, opt, device, second, ewc)
    return {
        "seed": seed,
        "exam_first": exam1,
        "exam_second": _hits(stage1, b6, b10, b14, b15, device, second),
        "retest_first": _hits(stage1, b6, b10, b14, b15, device, first),
    }


def _zero_init_layer(seed: int) -> nn.Linear:
    torch.manual_seed(seed + 1000)
    layer = nn.Linear(64, 20)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _freeze_linear_old_rows(layer: nn.Linear, k: int = 10):
    """冻住并联层旧类 0–(k-1) 的输出行：梯度置零 + 每步后回写原值。返回还原函数。

    形状同读出旧行冻结（O9 甲）的思路，只是搬到新加的并联层上，防止它扰动前 10 类。
    """
    old_w = layer.weight.data[:k].clone()
    old_b = layer.bias.data[:k].clone()
    idx = torch.arange(k)

    def _restore(_m=None):
        with torch.no_grad():
            layer.weight.data[:k] = old_w
            layer.bias.data[:k] = old_b

    layer.weight.register_hook(lambda g: g.index_fill(0, idx, 0.0))
    layer.bias.register_hook(lambda g: g.index_fill(0, idx, 0.0))
    _restore()
    return _restore


def _one_o3(seed, first, second, vocab, o3_input: str, freeze_old: bool = False) -> dict:
    stage1, b6, b10, b14, b15, opt, _opt_wh, device = _fresh_same_arch(seed, vocab, "char")
    # 前 10 正常训（与基线同）。
    _teach_slow(stage1, b6, b10, b14, b15, opt, device, first)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first)

    # 慢部分整段冻住。
    for mod in (stage1, b6, b10, b14, b15):
        for p in mod.parameters():
            p.requires_grad_(False)
    o3 = _zero_init_layer(seed)
    opt_o3 = torch.optim.Adam(o3.parameters(), lr=3e-3)
    restore = _freeze_linear_old_rows(o3, 10) if freeze_old else None
    _teach_o3(stage1, b6, b10, b14, b15, o3, opt_o3, device, second, o3_input, restore)
    if restore is not None:
        restore()
    return {
        "seed": seed,
        "o3_input": o3_input,
        "freeze_old": freeze_old,
        "exam_first": exam1,
        "exam_second": _hits(stage1, b6, b10, b14, b15, device, second, o3, o3_input),
        "retest_first": _hits(stage1, b6, b10, b14, b15, device, first, o3, o3_input),
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    arm_specs = [
        ("baseline", None, False),
        ("o3_r64", "r64", False),
        ("o3_s1", "s1", False),
        ("o3_r64_freezeold", "r64", True),
        ("o3_s1_freezeold", "s1", True),
    ]
    for name, o3_in, freeze_old in arm_specs:
        seeds = []
        for seed in SEEDS:
            if name == "baseline":
                rec = _one_baseline(seed, first, second, vocab)
            else:
                rec = _one_o3(seed, first, second, vocab, o3_in, freeze_old)
            seeds.append(rec)
            print(name, rec, flush=True)
        arms.append({"arm": name, "seeds": seeds})
    path = OUTBOX / "n0-o3-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-o3-compare-v0",
        "note": f"从初值另起。词表只有教学句。8 epoch，{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）。O3：慢部分（B1a-B5、B6、B10、B14/B15）整段冻住，新加一张与读出并联的全 0 快层（零初始化 Linear(64,20)），后 10 条只改这一张。缺口「乘哪一个 64 维」用 o3_r64（广播向量）/ o3_s1（慢核脉冲）两臂实测；freezeold 臂再把并联层旧类行冻结以保住前 10。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
