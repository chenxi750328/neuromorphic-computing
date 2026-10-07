#!/usr/bin/env python3
"""B6 缺口待裁支撑：让 B6「复活」的任务数会否改善？（只读并排对照，推进面）。

背景：已证主路径训练后 B6 恒不发放（有符号第三因子 `m_t` 把 `wf_in` 推净负，
见 `n0-b6-*` 探针）。待裁问题之一是「若 B6 活着，任务数会否改善」。本探针
**不改主路径默认行为**，只做一条**并排臂**：把 `Wf` 的更新从「三因子（读 `m_t`）」
换成**已测的 `O2Stdp` 无标签迹规则**（`o2_stdp` 路径，它让 B6 有放电），两臂
**从初值各起、不写检查点**，比**任务准确率（前10/后10/再考）** + B6 放电量。

判读：
- 若 `o2_alive` 任务数 ≤ baseline → **「让 B6 活」本身不自动改善任务**（修复 B6
  不是「免费的收益」，须谨慎）。
- 若 `o2_alive` 明显更高 → 强信号，支撑「B6 复活值得做」。

只写 `n0-b6-alive-arm-probe.json`，不覆盖官方证据、不写检查点。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import OUTBOX
from chendong_exam_facts import _facts
from chendong_n0_ind_probe import _build, _fisher, _hits, split_stages, compare_vocab
from chendong_n0_o2_trigger_probe import _wf_stats
from chendong_n0_task_metric_caveat_probe import _activity_stats
from chendong_n0_full_arch_train import LAMBDA_EWC, zero_frozen_b10_moments
from s5_o2_stdp import O2Stdp
from s5_arch_blackboard import Blackboard
from s5_arch_outer_loop import run_outer_loop
from s5_arch_consolidate import consolidate_sentence
from s5_b4_latency import make_b5_lif

EPOCHS = 8
K_LOOP = 6
SEEDS = tuple(int(x) for x in os.environ.get("N0_SEEDS", "0,1,2").split(","))


def _teach(stage1, b6, b10, b14, b15, opt, device, rows, ewc, ind_head, ind_opt, o2) -> None:
    """复制 ind_probe._teach，多传一个 o2（None=三因子原行为；O2Stdp=无标签迹规则）。"""
    for _epoch in range(EPOCHS):
        for rec in rows:
            bb = Blackboard()
            v = stage1._b1a_b2a_b3(rec["teach"], device)
            write_log: list[dict] = []
            run_outer_loop(
                v, b6, b10, b14, b15, lambda: make_b5_lif(beta=0.9), bb,
                y=int(rec["label"]), teach=True, k_loop=K_LOOP,
                train_wp_opt=opt, train_wh_opt=opt, update_wg=True,
                write_log=write_log, wh_cap_supervise=True, ewc=ewc,
                ind_head=ind_head, ind_opt=ind_opt, ind_input=None,
                o2_stdp=o2,
            )
            consolidate_sentence(b6, b10, bb, write_log)


def _one(seed, first, second, vocab, arm: str) -> dict:
    stage1, b6, b10, b14, b15, opt, device, ind_head, ind_opt = _build(seed, vocab, False)
    o2 = O2Stdp(b6) if arm == "o2_alive" else None

    _teach(stage1, b6, b10, b14, b15, opt, device, first, None, ind_head, ind_opt, o2)
    exam1 = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, False, None)

    fisher, theta, named = _fisher(stage1, b6, b10, b14, b15, opt, device, first)
    ewc = {"fisher": fisher, "theta_star": theta, "lambda": LAMBDA_EWC, "named_params": named}
    b10.freeze_fc_rows(range(0, 10))
    zero_frozen_b10_moments(opt, b10)

    _teach(stage1, b6, b10, b14, b15, opt, device, second, ewc, ind_head, ind_opt, o2)
    exam2 = _hits(stage1, b6, b10, b14, b15, device, second, ind_head, False, None)
    retest = _hits(stage1, b6, b10, b14, b15, device, first, ind_head, False, None)
    activity = _activity_stats(stage1, b6, b10, device, first)
    wf = _wf_stats(b6.Wf)
    return {
        "seed": seed,
        "exam_first": exam1,
        "exam_second": exam2,
        "retest_first": retest,
        "b6_sf_spikes": activity["sf_spikes_total"],
        "b6_s1_spikes": activity["s1_spikes_total"],
        "wf_final": wf,
    }


def main() -> int:
    rows = _facts()
    first, second = split_stages(rows)
    vocab = compare_vocab(rows)
    arms = []
    for arm in ("baseline", "o2_alive"):
        seeds = [_one(seed, first, second, vocab, arm) for seed in SEEDS]
        arms.append({"arm": arm, "seeds": seeds})
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kind": "probe",
        "note": "B6 复活臂 vs 主路径：任务准确率对照（不改主路径默认）",
        "epochs": EPOCHS,
        "arms": arms,
    }
    out = OUTBOX / "n0-b6-alive-arm-probe.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
