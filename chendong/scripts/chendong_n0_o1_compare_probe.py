#!/usr/bin/env python3
"""O1 并排对照：三张表（字突触 B2a / 读出 B10 / 命题突触 Wp）改走记分表，不走 Adam。

外积定义见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 6 条（2026-10-04 补写）。

五臂：
  baseline      三张表走 Adam（现在这条）
  o1_E          只字突触换记分表
  o1_10         只读出换记分表
  o1_p          只 Wp 换记分表
  o1_all        三张全换

从初值另起、同一张考卷、种子 0/1/2。先教前 10、再教后 10（阶段二冻读出第 0–9 行）。
三个数：前 10 / 后 10 / 再考前 10，满分 10。不写检查点。不改 τ、λ。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_full_arch_train import (
    LAMBDA_EWC,
    ewc_named_params,
    zero_frozen_b10_moments,
)
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_consolidate import consolidate_sentence
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop, wh_cap_bce
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_o1_local import O1Local
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = (0, 1, 2)
import torch.optim as optim


def split_stages(rows):
    if len(rows) != 20:
        raise ValueError(len(rows))
    return rows[:10], rows[10:]


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _idf_onehot(stage1, text: str) -> torch.Tensor:
    """本句 idf 加权字独热 x_E：[表长]，出现在句中的字位置放 idf 权重。"""
    x = torch.zeros(stage1.syn.weight.shape[0])
    for ch in list(text or "") or ["\0"]:
        i = stage1.vocab.id_of(ch)
        x[i] += float(stage1.idf_by_id[i])
    return x


def _build(seed, vocab, arm):
    device = torch.device("cpu")
    torch.manual_seed(seed)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9, front="char")
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()

    use_syn = arm in ("o1_E", "o1_all")
    use_ro = arm in ("o1_10", "o1_all")
    use_prop = arm in ("o1_p", "o1_all")

    params = []
    if not use_syn:
        params += list(stage1.syn.parameters())
    if not use_ro:
        params += list(b10.parameters())
    if not use_prop:
        params += list(b14.Wp.parameters())
    params += list(b15.Wh.parameters())
    opt = optim.Adam(params, lr=3e-3, weight_decay=0.0)

    o1 = None
    if arm != "baseline":
        o1 = O1Local(
            stage1=stage1 if use_syn else None,
            readout=b10 if use_ro else None,
            proposition=b14 if use_prop else None,
        )
    return stage1, b6, b10, b14, b15, opt, o1, device


def _hits(stage1, b6, b10, b14, b15, device, rows, o1=None) -> int:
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


def _ewc_named(stage1, b10, b14, b15, arm):
    """Fisher 只覆盖仍走 Adam 的突触。换记分表的表不进 EWC。"""
    named = ewc_named_params(stage1, b10, b14, b15, "char")
    if arm in ("o1_E", "o1_all"):
        named.pop("b2a", None)
    if arm in ("o1_10", "o1_all"):
        named.pop("b10.fc.weight", None)
        named.pop("b10.fc.bias", None)
    if arm in ("o1_p", "o1_all"):
        named.pop("b14.Wp.weight", None)
    return named


def _fisher(stage1, b6, b10, b14, b15, opt, device, rows, arm):
    named = _ewc_named(stage1, b10, b14, b15, arm)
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


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, o1=None, ewc=None) -> None:
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            x_E = _idf_onehot(stage1, rec["teach"]) if (o1 is not None and o1.e_syn is not None) else None
            write_log: list[dict] = []
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=6,
                train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                write_log=write_log, wh_cap_supervise=True, ewc=ewc,
                o1_local=o1, x_E=x_E,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, arm) -> dict:
    stage1, b6, b10, b14, b15, opt, o1, device = _build(seed, vocab, arm)
    _teach(stage1, b6, b10, b14, b15, opt, device, first, o1)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, o1)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first, arm)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}

    # 阶段二冻读出旧类行。Adam 路走 hook；记分表路按行屏蔽。
    if o1 is None or o1.e_readout is None:
        b10.freeze_fc_rows(range(0, 10))
        zero_frozen_b10_moments(opt, b10)
    else:
        o1.readout_freeze_rows = list(range(0, 10))

    _teach(stage1, b6, b10, b14, b15, opt, device, second, o1, ewc)
    return {
        "seed": seed,
        "arm": arm,
        "exam_first": exam1,
        "exam_second": _hits(stage1, b6, b10, b14, b15, device, second, o1),
        "retest_first": _hits(stage1, b6, b10, b14, b15, device, first, o1),
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for arm in ("baseline", "o1_E", "o1_10", "o1_p", "o1_all"):
        seeds = []
        for seed in SEEDS:
            rec = _one(seed, first, second, vocab, arm)
            seeds.append(rec)
            print(arm, rec, flush=True)
        arms.append({"arm": arm, "seeds": seeds})
    path = OUTBOX / "n0-o1-compare-latest.json"
    path.write_text(json.dumps({
        "schema": "n0-o1-compare-v0",
        "note": "三张表改记分表（e←0.8e+σ(膜电位)⊗前脉冲；W←clip(W+0.02·m·e,±1)），从初值另起，8 epoch，三种子，先教前10再教后10，阶段二冻读出0-9行，λ=100。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "written_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
