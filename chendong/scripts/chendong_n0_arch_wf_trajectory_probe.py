#!/usr/bin/env python3
"""复核诊断：Wf 是否真的"学不动"，还是学动了但方向没帮上 PG-2。

总裁 2026-09-24 追问（原话）："网络的原理必然有参数被学习和调整，不可能初始值
导致这种问题，除非网络流程有问题，参数没有从学习中调节。"——这是对的追问，
之前的诊断只报了聚合均值（80次的平均novelty=0.027），没有报"Wf有没有真的在
学"和"学的过程中novelty有没有跟着变"这条轨迹。本脚本补上，按epoch打点。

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


def trajectory(seed: int) -> dict:
    torch.manual_seed(seed)
    rows = _facts()
    first = rows[:10]
    vocab = build_vocab([r["teach"] for r in rows])
    stage1 = ArchStage1(vocab, d_h=64, t_steps=8, beta=0.9)
    torch.manual_seed(seed)
    b6, b10, b14, b15 = B6FastLayer(), B10Readout(), B14Proposition(), B15OuterLoop()
    wf_init = b6.Wf.clone()

    opt_wp = optim.Adam(
        list(stage1.syn.parameters()) + list(b10.parameters()) + list(b14.Wp.parameters()), lr=3e-3
    )
    opt_wh = optim.Adam(b15.Wh.parameters(), lr=1e-2)
    device = torch.device("cpu")

    per_epoch: list[dict] = []

    for epoch in range(EPOCHS):
        nov2_epoch: list[float] = []
        for rec in first:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=6,
                train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
            )
            last_step = out["per_step"][-1]
            if last_step.get("stop") == "H2_prop_gate_fail":
                nov2_epoch.append(last_step["nov2"])

        wf_norm_now = float(b6.Wf.norm())
        wf_delta_from_init = float((b6.Wf - wf_init).norm())
        wf_max_abs = float(b6.Wf.abs().max())
        wf_frac_saturated = float((b6.Wf.abs() > 0.99).float().mean())

        per_epoch.append({
            "epoch": epoch,
            "wf_norm": wf_norm_now,
            "wf_delta_from_init": wf_delta_from_init,
            "wf_max_abs": wf_max_abs,
            "wf_frac_saturated_at_clip": wf_frac_saturated,
            "pg2_novelty_mean_this_epoch": sum(nov2_epoch) / len(nov2_epoch) if nov2_epoch else None,
            "pg2_fail_count_this_epoch": len(nov2_epoch),
        })

    return {"seed": seed, "wf_init_norm": float(wf_init.norm()), "per_epoch": per_epoch}


def main() -> int:
    seeds = [0, 1, 2]
    results = [trajectory(s) for s in seeds]
    payload = {
        "schema": "chendong-n0-arch-wf-trajectory-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "purpose": (
            "复核总裁2026-09-24追问：Wf初值方差小≠学不动，本脚本按epoch打点看"
            "Wf有没有真的在学、以及PG-2 novelty是否跟着Wf增长而改善。诊断脚本，"
            "不产生训练结果，不进gate/diagnostic判据。"
        ),
        "seeds": seeds,
        "results": results,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "n0-arch-wf-trajectory-probe-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
