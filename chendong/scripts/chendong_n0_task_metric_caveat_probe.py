#!/usr/bin/env python3
"""任务准确率口径是否也受「表征塌缩」假象支配（诊断探针，推进面）。

背景：§5.2 断言「任务准确率（前10/后10/再考）对表征塌缩**不单调**、更抗假象」，
但该断言**尚无实测**（属我自己新引入的论断，须按 §2.2 自审）。

本探针**不改任何机制**，只在已有的任务准确率臂（baseline=B10、ind=独立头）上，
**同时**记：① 任务准确率（沿用现口径）；② B6 快层表征的范数与**跨事实余弦**
（塌缩判别量，与 O2/STDP 同款）。

判读：
- 若准确率高的臂其 B6 表征**也塌缩**（跨事实余弦→~0.99）→ §5.2 断言被**证伪**。
- 若准确率高的臂其 B6 表征**仍判别**（跨事实余弦低）→ §5.2 断言**成立**。

只写 `n0-task-metric-caveat-probe.json`，不覆盖官方 ind 证据、不写检查点。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_ind_probe import _build, _fisher, _hits, _teach, split_stages, compare_vocab
from chendong_n0_o2_trigger_probe import _wf_stats
from s5_arch_blackboard import Blackboard, run_one_sample_tick_loop
from s5_b4_latency import make_b5_lif
from s5_arch_outer_loop import run_outer_loop
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments

EPOCHS = 8
K_LOOP = 6
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def _tick_activity(stage1, b6, b10, device, text) -> tuple[float, float]:
    """直接读一拍 8 tick 的慢核脉冲累计(s1)与快层累计(sf)，定位 B6 沉默在上游还是自身。"""
    bb = Blackboard()
    v = stage1._b1a_b2a_b3(text, device)
    with torch.no_grad():
        st = run_one_sample_tick_loop(
            v, b6, b10, bb, make_b5_lif(beta=0.9), y=None, t_steps=8, teach=False
        )
    return float(st["acc1_spikes"].sum()), float(st["acc_f_spikes"].sum())


def _activity_stats(stage1, b6, b10, device, rows) -> dict:
    s1_total = 0.0
    sf_total = 0.0
    n_s1_silent = 0
    for rec in rows:
        a, f = _tick_activity(stage1, b6, b10, device, rec["exam"])
        s1_total += a
        sf_total += f
        if a == 0.0:
            n_s1_silent += 1
    return {
        "s1_spikes_total": round(s1_total, 4),
        "sf_spikes_total": round(sf_total, 4),
        "n_s1_silent_rows": n_s1_silent,
    }


def _exam_reprs(stage1, b6, b10, b14, b15, device, rows, ind_head, use_ind, ind_input) -> torch.Tensor:
    """答题时**真实**的 B6 表征（外层循环返回的 `b6_repr`），非无反馈读取。"""
    reps = []
    for rec in rows:
        bb = Blackboard()
        v = stage1._b1a_b2a_b3(rec["exam"], device)
        with torch.no_grad():
            out = run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=None, teach=False, k_loop=K_LOOP, ind_head=ind_head, ind_input=ind_input,
            )
        reps.append(out["b6_repr"].detach().reshape(-1).float())
    return torch.stack(reps)


def _repr_stats_from(t: torch.Tensor) -> dict:
    cross = float(F.cosine_similarity(t.unsqueeze(0), t.unsqueeze(1), dim=2).mean())
    return {
        "repr_norm_mean": round(float(t.norm(dim=1).mean()), 6),
        "cross_fact_cos": round(cross, 6),
        "n_silent_rows": int((t.norm(dim=1) == 0).sum()),
    }


def _one(seed, first, second, vocab, use_ind, ind_input) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, use_ind)
    wf0 = _wf_stats(b6.Wf)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, ind_input)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, ind_input)
    repr_after_first = _repr_stats_from(_exam_reprs(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, ind_input))
    wf_after_first = _wf_stats(b6.Wf)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, ind_input)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, ind_head, use_ind, ind_input)
    retest = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, ind_input)
    repr_final = _repr_stats_from(_exam_reprs(stage1, b6, b10, b14, b15, device, first, ind_head, use_ind, ind_input))
    wf_final = _wf_stats(b6.Wf)
    activity_final = _activity_stats(stage1, b6, b10, device, first)

    return {
        "seed": seed,
        "exam_first": exam1,
        "exam_second": exam2,
        "retest_first": retest,
        "repr_after_first": repr_after_first,
        "repr_final": repr_final,
        "wf0": wf0,
        "wf_after_first": wf_after_first,
        "wf_final": wf_final,
        "activity_final": activity_final,
    }


def main() -> None:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for name, use_ind, ind_input in (
        ("baseline", False, "front"),
        ("ind", True, "front"),
    ):
        seeds = [_one(seed, first, second, vocab, use_ind, ind_input) for seed in SEEDS]
        for rec in seeds:
            print(name, json.dumps(rec, ensure_ascii=False), flush=True)
        arms.append({"arm": name, "ind_input": ind_input, "seeds": seeds})

    path = OUTBOX / "n0-task-metric-caveat-probe.json"
    path.write_text(json.dumps({
        "schema": "n0-task-metric-caveat-probe-v0",
        "note": "任务准确率口径是否也受表征塌缩假象支配（诊断）：在 baseline(B10)/ind(独立头) 两臂上同时记任务准确率与 B6 表征范数/跨事实余弦（与 O2/STDP 同款判别量）。不改机制、不写检查点。",
        "epochs": EPOCHS,
        "seeds": [int(s) for s in SEEDS],
        "written_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "arms": arms,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
