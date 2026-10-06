#!/usr/bin/env python3
"""安全旁路并排对照（设计稿第 15 条）。

公式见 docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md 第 15 条（2026-10-04 补写）：

- 规则写在答题时刻，不改 8 拍、不改权重；读 B10 累计分数的置信度 + B6 快层表征。
- 置信度 < conf_threshold 时改走规则：取 B6 表征最近的类别原型当答案；否则取 20 类 argmax。
- 原型在教学时由网络自己按标签记（滑动平均）。

同一张训好的网，只比「答题规则」：baseline=20 类 argmax；bypass=置信度门控（多个阈值）。
从初值另起、8 epoch、种子 0/1/2、先教前 10 再教后 10（阶段二冻读出 0–9 行 + EWC λ=100）。
三个数前 10 / 后 10 / 再考前 10（满分 10）。记录旁路触发次数。不写检查点。不改 τ、λ。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim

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
from s5_safety_bypass import SafetyBypass
from s5_vocab import build_vocab

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))
T_STEPS = 8
K_LOOP = 6
CONF_GRID = (0.5, 0.9, 0.99)


def split_stages(rows):
    if len(rows) != 20:
        raise ValueError(len(rows))
    return rows[:10], rows[10:]


def compare_vocab(rows):
    return build_vocab([r["teach"] for r in rows])


def _build(seed, vocab):
    device = torch.device("cpu")
    torch.manual_seed(seed)
    stage1 = ArchStage1(vocab, d_h=64, t_steps=T_STEPS, beta=0.9, front="char")
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    params = (
        list(stage1.syn.parameters())
        + list(b10.parameters())
        + list(b14.Wp.parameters())
        + list(b15.Wh.parameters())
    )
    opt = optim.Adam(params, lr=3e-3, weight_decay=0.0)
    return stage1, b6, b10, b14, b15, opt, device


def _eval_arm(stage1, b6, b10, b14, b15, device, rows, bypass=None) -> tuple[int, int]:
    """返回 (命中数, 旁路触发数)。bypass=None 时用 20 类 argmax。"""
    n = 0
    trig = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=K_LOOP,
            )
        if bypass is None:
            pred = int(out["final_logits"].argmax(dim=-1).item())
        else:
            pred, did = bypass.decide(out["final_logits"], out["b6_repr"])
            trig += int(did)
        if pred == int(rec["label"]):
            n += 1
    return n, trig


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
            y=int(rec["label"]), teach=False, k_loop=K_LOOP,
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


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, bypass) -> None:
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            write_log: list[dict] = []
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=K_LOOP,
                train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                write_log=write_log, wh_cap_supervise=True, ewc=ewc,
            )
            if bypass is not None:
                bypass.observe(int(rec["label"]), out["b6_repr"])
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab) -> dict:
    stage1, b6, b10, b14, b15, opt, device = _build(seed, vocab)
    bypass = SafetyBypass(conf_threshold=0.5)  # 同一份原型，多个阈值只是 decide 时换 c

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, bypass)
    base1, _ = _eval_arm(stage1, b6, b10, b14, b15, device, first, None)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, bypass)
    base2, _ = _eval_arm(stage1, b6, b10, b14, b15, device, second, None)
    base_r, _ = _eval_arm(stage1, b6, b10, b14, b15, device, first, None)

    out = {
        "seed": seed,
        "baseline": {"exam_first": base1, "exam_second": base2, "retest_first": base_r},
        "bypass": {},
    }
    for c in CONF_GRID:
        bypass.conf_threshold = c
        bypass.n_bypass = 0
        bypass.n_total = 0
        b1, _ = _eval_arm(stage1, b6, b10, b14, b15, device, first, bypass)
        n_bypass_first = bypass.n_bypass
        bypass.conf_threshold = c
        bypass.n_bypass = 0
        bypass.n_total = 0
        b2, t2 = _eval_arm(stage1, b6, b10, b14, b15, device, second, bypass)
        bypass.conf_threshold = c
        bypass.n_bypass = 0
        bypass.n_total = 0
        br, _ = _eval_arm(stage1, b6, b10, b14, b15, device, first, bypass)
        out["bypass"][str(c)] = {
            "exam_first": b1,
            "exam_second": b2,
            "retest_first": br,
            "trigger_first": n_bypass_first,
            "trigger_second": t2,
        }
    return out


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    seeds = []
    for seed in SEEDS:
        rec = _one(seed, first, second, vocab)
        seeds.append(rec)
        print(rec, flush=True)
    # 默认 3 种子写原证据路径；扩样本时另写 -5seed，不覆盖旧证据。
    fname = "n0-safety-compare-latest.json" if len(SEEDS) == 3 else "n0-safety-compare-5seed.json"
    path = OUTBOX / fname
    path.write_text(json.dumps({
        "schema": "n0-safety-compare-v0",
        "note": f"安全旁路：答题时刻硬规则，读 B10 累计分数置信度 + B6 表征；置信度<conf_threshold 时取 B6 最近类别原型当答案。原型教学时按标签记滑动平均。同一张训好的网只比答题规则。8 epoch、{len(SEEDS)} 种子（{','.join(str(s) for s in SEEDS)}）、先教前10再教后10、阶段二冻读出0-9行、λ=100。阈值 0.5/0.9/0.99。不写检查点。",
        "checkpoint_written": False,
        "epochs": EPOCHS,
        "lambda_ewc": LAMBDA_EWC,
        "conf_grid": list(CONF_GRID),
        "written_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).astimezone().isoformat(),
        "seeds": seeds,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
