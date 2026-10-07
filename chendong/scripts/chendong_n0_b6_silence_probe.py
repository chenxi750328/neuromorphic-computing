#!/usr/bin/env python3
"""B6 训练后沉默真因·第一刀：直接量每拍输入电流 `wf_in`（只读诊断，推进面）。

上一拍（`chendong_n0_task_metric_caveat_probe.py`）已证伪两个假设：训练后 `Wf`
**饱和**（Fro 46–48）、上游 `s1` **照发**（319–322 脉冲），但 B6 `sf` 仅 1–3。

本探针**不改任何机制**，只在训练后的网上，把 `b6.step` 临时包一层（探针内
monkeypatch，不改 `s5_arch_blackboard.py` 一个字节），逐拍记：
  - `wf_in = s1 @ (Wf+G).T + broadcast` 的均值/最大；
  - `wf_in < 0` 占比（有符号 `Wf` 是否把整列推负）；
  - `wf_in > 1.0` 占比（够到 LIF 阈值 1.0 的比例）。

判读：
- 若 `wf_in` 几乎从不超过 1.0 → B6 沉默 = **输入量级/抵消**问题（不是 `Wf` 小、
  也不是没输入，而是输入**被抵消到阈值以下**）。
- 若 `wf_in` 常超 1.0 却仍不发 → 落 `lif_f` 膜动态，另行排查。

只写 `n0-b6-silence-probe.json`，不覆盖官方证据、不写检查点。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_ind_probe import _build, _fisher, _teach, split_stages, compare_vocab
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from s5_arch_blackboard import Blackboard, run_one_sample_tick_loop
from s5_b4_latency import make_b5_lif

EPOCHS = 8
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def _aggregate_wf_in(per_tick: list[tuple[float, float, float, float]]) -> dict:
    """纯聚合：把逐拍 (mean, max, neg_frac, above_thr_frac) 汇总。抽出来便于守卫测试。"""
    n = max(len(per_tick), 1)
    means = [p[0] for p in per_tick]
    maxes = [p[1] for p in per_tick]
    negs = [p[2] for p in per_tick]
    aboves = [p[3] for p in per_tick]
    n_ticks_any_above = sum(1 for m in maxes if m > 1.0)
    return {
        "n_ticks": len(per_tick),
        "wf_in_mean_avg": round(sum(means) / n, 6),
        "wf_in_mean_min": round(min(means), 6) if means else 0.0,
        "wf_in_mean_max": round(max(means), 6) if means else 0.0,
        "wf_in_max_max": round(max(maxes), 6) if maxes else 0.0,
        "neg_frac_avg": round(sum(negs) / n, 6),
        "above_thr_frac_avg": round(sum(aboves) / n, 6),
        "n_ticks_any_above_thr": n_ticks_any_above,
        "frac_ticks_any_above_thr": round(n_ticks_any_above / n, 6),
    }


def _wf_in_stats(stage1, b6, b10, device, rows) -> dict:
    """训练后只读：逐拍记 wf_in 统计。monkeypatch b6.step，探针内临时，不改源。"""
    per_tick: list[tuple[float, float, float, float]] = []
    orig_step = b6.step

    def wrapped(s1, blackboard_feedback, mem_f):
        wf_in = (
            s1 @ (b6.Wf.detach() + b6.G.detach()).T
            + blackboard_feedback.unsqueeze(0)
        )
        with torch.no_grad():
            per_tick.append(
                (
                    float(wf_in.mean()),
                    float(wf_in.max()),
                    float((wf_in < 0).to(torch.float32).mean()),
                    float((wf_in > 1.0).to(torch.float32).mean()),
                )
            )
        return orig_step(s1, blackboard_feedback, mem_f)

    b6.step = wrapped
    try:
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["exam"], device)
            with torch.no_grad():
                run_one_sample_tick_loop(
                    v, b6, b10, bb, make_b5_lif(beta=0.9), y=None, t_steps=8, teach=False
                )
    finally:
        b6.step = orig_step

    return _aggregate_wf_in(per_tick)


def _one(seed, first, second, vocab) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, False)

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, None)
    after_first = _wf_in_stats(stage1, b6, b10, device, first)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)
    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, None)
    final = _wf_in_stats(stage1, b6, b10, device, first)

    return {"seed": seed, "after_first": after_first, "final": final}


def main() -> int:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    results = []
    for seed in SEEDS:
        results.append(_one(seed, first, second, vocab))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kind": "probe",
        "note": "B6 训练后沉默真因·第一刀：只读量 wf_in（不改机制）",
        "threshold": 1.0,
        "seeds": results,
    }
    out = OUTBOX / "n0-b6-silence-probe.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
