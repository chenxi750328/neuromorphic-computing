#!/usr/bin/env python3
"""对照实验（不是设计变更）：Wf 初值方差从 0.05 提到候选值，重跑阶段一，
看①号数会不会真的改善。只为给裁示提供更硬的证据，不修改 s5_arch_blackboard.py
里的默认值，不当作已批准的架构调整。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §7.4（Wf 初值
写死 N(0,0.05)）与今天下午的诊断链（PG-2 卡点 → C2 从未发放 → Wf 太小）。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import torch
import torch.optim as optim

from _paths import OUTBOX
from chendong_exam_facts import _acc, _facts, _train
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_substrate import SmallLifReadout
from s5_vocab import build_vocab

EPOCHS = 8
N_CLS = 20
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def _acc_full_arch(stage1, b6, b10, b14, b15, rows, field) -> float:
    if not rows:
        return 0.0
    device = torch.device("cpu")
    hit = 0
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec[field], device)
        out = run_outer_loop(
            v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb, y=None, teach=False, k_loop=6
        )
        pred = int(out["final_logits"].argmax(dim=-1).item())
        if pred == int(rec["label"]):
            hit += 1
    return hit / len(rows)


def run_stage1_with_wf_std(seed: int, wf_init_std: float) -> dict:
    torch.manual_seed(seed)
    rows = _facts()
    first = rows[:10]
    vocab = build_vocab([r["teach"] for r in rows])

    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(seed)
    # 干净写法：std 在构造时一次性采样，不像"构造后再覆盖"那样多消耗一次
    # 随机数流、扰动 b10/b14/b15 的初值（上一轮实验的方法论问题已在文档记录）。
    b6 = B6FastLayer(wf_init_std=wf_init_std)
    b10, b14, b15 = B10Readout(), B14Proposition(), B15OuterLoop()

    opt_wp = optim.Adam(
        list(stage1.syn.parameters()) + list(b10.parameters()) + list(b14.Wp.parameters()), lr=3e-3
    )
    opt_wh = optim.Adam(b15.Wh.parameters(), lr=1e-2)
    device = torch.device("cpu")

    prop_gate_pass_count = 0
    total_steps = 0

    for _epoch in range(EPOCHS):
        for rec in first:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            out = run_outer_loop(
                v,
                b6,
                b10,
                b14,
                b15,
                lambda: make_b5_lif(beta=0.9),
                bb,
                y=int(rec["label"]),
                teach=True,
                k_loop=6,
                train_wp_opt=opt_wp,
                train_wh_opt=opt_wh,
                update_wg=True,
            )
            total_steps += out["k_stop"]
            if out["stop_reason"] not in ("H2",) or out["k_stop"] >= 2:
                prop_gate_pass_count += 1  # 粗略统计：走过了至少一次真正的命题（k_stop>=2 意味着第1步的PG过了）

    exam_first = _acc_full_arch(stage1, b6, b10, b14, b15, first, "exam")

    net_hash, opt_hash = _fresh_hash(seed, device)
    _train(net_hash, opt_hash, first, "teach", device, EPOCHS)
    hash_exam_first = _acc(net_hash, first, "exam", device)

    return {
        "seed": seed,
        "wf_init_std": wf_init_std,
        "exam_first_full_arch": exam_first,
        "exam_first_hash_paired": hash_exam_first,
        "line1_pass": exam_first >= hash_exam_first,
        "steps_with_k_stop_ge_2": prop_gate_pass_count,
        "total_outer_steps_used": total_steps,
    }


def _fresh_hash(seed: int, device: torch.device):
    torch.manual_seed(seed)
    net = SmallLifReadout(n_cls=N_CLS).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    return net, opt


def main() -> int:
    seeds = list(SEEDS)
    std_candidates = [0.05, 0.15, 0.3]  # 0.05=设计原值（对照），其余为实验候选

    all_results = {}
    for std in std_candidates:
        all_results[str(std)] = [run_stage1_with_wf_std(s, std) for s in seeds]

    summary = {}
    for std, rs in all_results.items():
        full = [r["exam_first_full_arch"] for r in rs]
        hash_ = [r["exam_first_hash_paired"] for r in rs]
        summary[std] = {
            "full_arch_mean": sum(full) / len(full),
            "hash_mean": sum(hash_) / len(hash_),
            "line1_pass": sum(1 for r in rs if r["line1_pass"]),
            "n_seeds": len(rs),
        }

    payload = {
        "schema": "chendong-n0-wf-std-experiment-v0",
        "ok": True,
        "has_neural_substrate": False,
        "decides_complete_architecture": False,
        "is_design_change": False,
        "purpose": "对照实验，不是设计变更；不改s5_arch_blackboard.py默认值；只为裁示提供证据",
        "spec": "docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §7.4（Wf写死N(0,0.05)）",
        "seeds": seeds,
        "results_by_wf_std": all_results,
        "summary_by_wf_std": summary,
        "note": (
            "Wf初值方差0.05是设计写死的原值（对照组）。0.15/0.3是实验候选，"
            "只跑出①号数看是否真改善，不代表已批准的架构调整，不据此擅自"
            "改s5_arch_blackboard.py。同一套并排哈希基准。"
        ),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    # 默认 3 种子写原证据路径；扩样本时另写 -5seed，不覆盖旧证据。
    out_name = "n0-wf-std-experiment-latest.json" if len(seeds) == 3 else "n0-wf-std-experiment-5seed.json"
    out = OUTBOX / out_name
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
