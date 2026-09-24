#!/usr/bin/env python3
"""诊断：教前10阶段80次外层循环为什么全靠H2停——拆PG-1/PG-2各自的novelty。

真源：docs/ops/完备类脑架构_N0规模实例_高级模型设计_V0.md §6.6.2 PROP-GATE。
不改任何主干代码，只做统计诊断，不产生训练结果，不进 gate/diagnostic 判据。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import torch
import torch.optim as optim

from _paths import OUTBOX
from chendong_exam_facts import _facts
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import make_b5_lif
from s5_vocab import build_vocab

EPOCHS = 8


def diagnose(seed: int) -> dict:
    torch.manual_seed(seed)
    rows = _facts()
    first = rows[:10]
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    opt_wp = optim.Adam(
        list(stage1.syn.parameters()) + list(b10.parameters()) + list(b14.Wp.parameters()), lr=3e-3
    )
    opt_wh = optim.Adam(b15.Wh.parameters(), lr=1e-2)
    device = torch.device("cpu")

    counts = {"H2_no_new_k": 0, "H2_prop_gate_fail": 0, "H1": 0, "H3": 0}
    nov1_vals: list[float] = []
    nov2_vals: list[float] = []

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
            last_step = out["per_step"][-1]
            stop = last_step.get("stop")
            if stop == "H2_no_new_k":
                counts["H2_no_new_k"] += 1
            elif stop == "H2_prop_gate_fail":
                counts["H2_prop_gate_fail"] += 1
                nov1_vals.append(last_step["nov1"])
                nov2_vals.append(last_step["nov2"])
            elif out["stop_reason"] == "H1":
                counts["H1"] += 1
            elif out["stop_reason"] == "H3":
                counts["H3"] += 1

    return {
        "seed": seed,
        "stop_reason_counts": counts,
        "pg1_novelty_mean": sum(nov1_vals) / len(nov1_vals) if nov1_vals else None,
        "pg1_novelty_max": max(nov1_vals) if nov1_vals else None,
        "pg2_novelty_mean": sum(nov2_vals) / len(nov2_vals) if nov2_vals else None,
        "pg2_novelty_max": max(nov2_vals) if nov2_vals else None,
    }


def main() -> int:
    seeds = [0, 1, 2]
    results = [diagnose(s) for s in seeds]
    payload = {
        "schema": "chendong-n0-full-arch-diag-v0",
        "ok": True,
        "has_neural_substrate": False,
        "purpose": "诊断脚本，不产生训练结果，不进 gate/diagnostic 判据",
        "seeds": seeds,
        "results": results,
        "note": (
            "查80次外层循环停机原因构成。PG-2(对c3_k感觉直达)novelty持续低于"
            "阈值0.15是当前卡点：黑板竞争选出的NEW_k常是C3本身或很像C3，命题层"
            "(Wp初值单位阵)加工完还是长得像原始输入。门本身没坏(正是PG-2设计"
            "目的)，真因待查：C1/C2训练早期能否竞争赢过C3。"
        ),
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "n0-full-arch-diag-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
