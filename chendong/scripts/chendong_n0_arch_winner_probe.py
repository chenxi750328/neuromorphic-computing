#!/usr/bin/env python3
"""复核诊断第二步：Wf 明明在学（见 wf-trajectory-probe），为什么 PG-2 novelty
没跟着变好？查黑板竞争里 C1/C2/C3 到底谁在赢槏位——如果 C2 从头到尾都赢不了
C3，那 B14 处理的内容一直是"C3味"的，跟 Wf 学没学、学多大都无关，真正卡点在
竞争打分那一步，不在 Wf 初值。

不改任何主干代码，只做统计诊断，只读，不产生训练结果，不进 gate/diagnostic 判据。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import torch
import torch.optim as optim

from _paths import OUTBOX
from chendong_exam_facts import _facts
from s5_arch_blackboard import B6FastLayer, B10Readout, Blackboard, _score
from s5_arch_outer_loop import B14Proposition, B15OuterLoop, run_outer_loop
from s5_arch_stage1 import ArchStage1
from s5_b4_latency import latency_encode, make_b5_lif
from s5_vocab import build_vocab

EPOCHS = 8


def _winner_counts_for_current_state(b6, stage1, first, device) -> dict:
    """不改 b6/b10 任何状态：只读地跑一遍 8 拍，逐拍记录 C1/C2/C3 谁分最高。"""
    counts = {"C1": 0, "C2": 0, "C3": 0}
    c2_score_sum = 0.0
    c3_score_sum = 0.0
    n_ticks = 0
    for rec in first:
        v = stage1._b1a_b2a_b3(rec["teach"], device)
        spikes4 = latency_encode(v, 8, 1.0)
        lif5 = make_b5_lif(beta=0.9)
        mem5 = lif5.init_leaky()
        mem_f, _e = b6.init_state()
        acc1 = torch.zeros(1, 64)
        acc_f = torch.zeros(1, 64)
        prev_broadcast = torch.zeros(64)
        for t in range(8):
            x4 = spikes4[t]
            s1, mem5 = lif5(x4, mem5)
            sf, mem_f = b6.step(s1, prev_broadcast, mem_f)
            acc1 = acc1 + s1
            acc_f = acc_f + sf
            c3_vec = x4.squeeze(0).abs()
            scores = {
                "C1": _score(acc1.squeeze(0)),
                "C2": _score(acc_f.squeeze(0)),
                "C3": _score(c3_vec),
            }
            winner = max(scores, key=lambda k: scores[k])
            counts[winner] += 1
            c2_score_sum += scores["C2"]
            c3_score_sum += scores["C3"]
            n_ticks += 1
    return {
        "winner_counts": counts,
        "c2_score_mean": c2_score_sum / max(n_ticks, 1),
        "c3_score_mean": c3_score_sum / max(n_ticks, 1),
        "n_ticks": n_ticks,
    }


def run(seed: int) -> dict:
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

    winner_at_epoch0_before_training = _winner_counts_for_current_state(b6, stage1, first, device)

    for epoch in range(EPOCHS):
        for rec in first:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=6,
                train_wp_opt=opt_wp, train_wh_opt=opt_wh, update_wg=True,
            )
        if epoch == 0:
            winner_after_epoch0 = _winner_counts_for_current_state(b6, stage1, first, device)

    winner_after_epoch7 = _winner_counts_for_current_state(b6, stage1, first, device)

    return {
        "seed": seed,
        "before_any_training": winner_at_epoch0_before_training,
        "after_epoch0": winner_after_epoch0,
        "after_epoch7": winner_after_epoch7,
    }


def main() -> int:
    seeds = [0, 1, 2]
    results = [run(s) for s in seeds]
    payload = {
        "schema": "chendong-n0-arch-winner-probe-v0",
        "ok": True,
        "has_neural_substrate": False,
        "purpose": (
            "复核为何Wf在学(见wf-trajectory-probe)但PG-2没跟着变好：查C1/C2/C3"
            "谁在赢黑板竞争打分。若C2从头到尾都赢不了C3，说明卡点在竞争打分/"
            "黑板选择那一步，不在Wf初值本身。诊断脚本，不进gate判据。"
        ),
        "seeds": seeds,
        "results": results,
        "logged_at": datetime.now(timezone.utc).astimezone().isoformat(),
    }
    OUTBOX.mkdir(parents=True, exist_ok=True)
    out = OUTBOX / "n0-arch-winner-probe-latest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
